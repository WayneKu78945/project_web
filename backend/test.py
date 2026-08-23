import os
import cv2
import numpy as np
import pickle
import torch
import pandas as pd
from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm
import warnings
import random
warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')
from collections import Counter

# ====== One Euro Filter (速度自適應平滑) + Conf Gating ======
class OneEuroFilter:
    """
    One Euro Filter - 速度自適應低通濾波器
    
    特點:
    - 靜止時: 高度平滑，減少抖動
    - 快速移動時: 降低平滑，減少延遲
    
    支援 Conf Gating: 置信度低的關節點不更新，沿用上一幀值
    """
    def __init__(self, min_cutoff=1.4, beta=0.04, d_cutoff=1.0, 
                 num_keypoints=17, conf_threshold=0.3):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.num_keypoints = num_keypoints
        self.conf_threshold = conf_threshold
        
        self.x_prev = None
        self.dx_prev = None
        self.initialized = False
        self.update_mask = None
        
    def _smoothing_factor(self, t_e, cutoff):
        r = 2 * np.pi * cutoff * t_e
        return r / (r + 1)
    
    def _exponential_smoothing(self, alpha, x, x_prev):
        return alpha * x + (1 - alpha) * x_prev
    
    def update(self, keypoints, conf_scores=None, dt=1/30):
        keypoints = keypoints.astype(np.float32)
        t_e = dt
        
        if not self.initialized:
            self.x_prev = keypoints.copy()
            self.dx_prev = np.zeros_like(keypoints)
            self.initialized = True
            self.update_mask = np.ones(self.num_keypoints, dtype=bool)
            return self.x_prev
        
        if conf_scores is not None:
            self.update_mask = conf_scores >= self.conf_threshold
        else:
            self.update_mask = np.ones(self.num_keypoints, dtype=bool)
        
        for i in range(self.num_keypoints):
            if not self.update_mask[i]:
                continue
            
            dx = (keypoints[i] - self.x_prev[i]) / t_e
            alpha_d = self._smoothing_factor(t_e, self.d_cutoff)
            dx_hat = self._exponential_smoothing(alpha_d, dx, self.dx_prev[i])
            
            speed = np.linalg.norm(dx_hat)
            cutoff = self.min_cutoff + self.beta * speed
            alpha = self._smoothing_factor(t_e, cutoff)
            
            x_hat = self._exponential_smoothing(alpha, keypoints[i], self.x_prev[i])
            
            self.x_prev[i] = x_hat
            self.dx_prev[i] = dx_hat
        
        return self.x_prev.copy()
    
    def reset(self):
        self.x_prev = None
        self.dx_prev = None
        self.initialized = False
        self.update_mask = None


# ====== Root-Center + Normalize (使用骨架尺度) ======
def root_center_normalize(keypoints, img_shape):
    """
    將關鍵點進行 root-center 和 normalize 處理 (使用骨架尺度)
    
    Args:
        keypoints: 關鍵點座標 (numpy array, shape: [17, 2])
        img_shape: 圖片尺寸 (h, w)
    
    Returns:
        normalized_keypoints: 正規化後的關鍵點座標
        skeleton_scale: 骨架尺度 (軀幹長度)
    """
    h, w = img_shape
    keypoints = keypoints.astype(np.float32).copy()
    
    # 計算 root center (髖部中心)
    left_hip = keypoints[11]
    right_hip = keypoints[12]
    root_center = (left_hip + right_hip) / 2
    
    # 計算骨架尺度 (軀幹長度)
    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]
    shoulder_center = (left_shoulder + right_shoulder) / 2
    torso_length = np.linalg.norm(shoulder_center - root_center)
    
    # 避免除以零
    skeleton_scale = max(torso_length, 1.0)
    
    # 以 root center 為原點進行平移
    keypoints_centered = keypoints - root_center
    
    # 使用骨架尺度進行正規化
    keypoints_centered = keypoints_centered / skeleton_scale
    
    return keypoints_centered, skeleton_scale


# ====== COCO 17 關節點定義 ======
COCO_KEYPOINTS = [
    'nose',           # 0
    'left_eye',       # 1
    'right_eye',      # 2
    'left_ear',       # 3
    'right_ear',      # 4
    'left_shoulder',  # 5
    'right_shoulder', # 6
    'left_elbow',     # 7
    'right_elbow',    # 8
    'left_wrist',     # 9
    'right_wrist',    # 10
    'left_hip',       # 11
    'right_hip',      # 12
    'left_knee',      # 13
    'right_knee',     # 14
    'left_ankle',     # 15
    'right_ankle'     # 16
]

# ====== 設定 ======
class Config:
    # 模型設定
    POSE_MODEL_PATH = "yolo26x-pose.pt"
    CONFIDENCE_THRESHOLD = 0.5
    
    # 資料集路徑
    VIDEO_ROOT = r"C:\Users\WayneKu\Desktop\project_2\video"
    LABEL_ROOT = r"C:\Users\WayneKu\Desktop\project_2\label"
    OUTPUT_PKL_PATH = r"C:\Users\WayneKu\Desktop\project_2\skeleton_data.pkl"
    
    # 類別定義 (根據你的資料集調整)
    #LABEL_MAP = {
    #    'Expert': 0,      # CG/Expert
    #    'NotExpert': 1,   # CG/NotExpert
    #    'BackPain': 2,    # GPP/BackPain
    #    'Parkinson': 3,   # GPP/Parkinson
    #    'Stroke': 4       # GPP/Stroke
    #}
    
    # 訓練/驗證分割比例
    TRAIN_RATIO = 0.8
    
    # 是否使用 GPU
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # One Euro Filter 設定
    ONE_EURO_MIN_CUTOFF = 1.4      # 靈敏度（越小越平滑）
    ONE_EURO_BETA = 0.04           # 速度係數（越大對快速移動越靈敏）
    ONE_EURO_D_CUTOFF = 1.0        # 導數濾波器截止頻率
    CONF_GATING_THRESHOLD = 0.3   # Conf Gating 閾值
    
    # 是否啟用各項處理
    ENABLE_ONE_EURO_FILTER = True
    ENABLE_ROOT_CENTER_NORMALIZE = False
    
    # 無效關節點 (臉部點對於 squat 不重要)
    # 0: 鼻子, 1: 左眼, 2: 右眼, 3: 左耳, 4: 右耳
    INVALID_KEYPOINTS = [0, 1, 2, 3, 4]  # 臉部點設為無效

def score_to_label(score):
    """將 clinical TS 分數轉換為類別標籤"""
    if score <= 30:
        return 0   # low
    elif score < 42:
        return 1   # mid
    else:
        return 2   # high


def get_label_from_excel(label_root, category, subject_id, exercise_num):
    """
    從 Excel 檔案讀取 clinical TS 分數
    
    Args:
        label_root: label 資料夾根目錄
        category: 類別 (如 'CG/Expert', 'CG/NotExpert', 'GPP/BackPain' 等)
        subject_id: 受試者 ID (如 'E_ID1', 'NE_ID1', 'P_ID1' 等)
        exercise_num: 運動編號 (如 1, 2, 3, 4, 5)
    
    Returns:
        float: clinical TS 分數，如果找不到則返回 0
    """
    # 建立 Excel 檔案路徑
    # 路徑結構: label/CG/Expert/E_ID1/Es5/Label/ClinicalAssessment_E_ID1.xlsx
    excel_path = Path(label_root) / category / subject_id / f"Es{exercise_num}" / "Label" / f"ClinicalAssessment_{subject_id}.xlsx"
    
    if not excel_path.exists():
        print(f"找不到 Excel 檔案: {excel_path}")
        return 0.0
    
    try:
        df = pd.read_excel(excel_path)
        column_name = f"clinical TS Ex#{exercise_num}"
        
        if column_name in df.columns:
            score = df[column_name].iloc[0]
            return float(score) if pd.notna(score) else 0.0
        else:
            print(f"找不到欄位: {column_name}")
            return 0.0
    except Exception as e:
        print(f"讀取 Excel 錯誤: {e}")
        return 0.0


def get_center_person(results, frame_width, frame_height):
    """從偵測結果中選擇最接近畫面中心的人，並返回關鍵點和置信度"""
    if not results or len(results[0].keypoints.xy) == 0:
        return None, None
    
    frame_center_x = frame_width / 2
    frame_center_y = frame_height / 2
    
    all_keypoints = results[0].keypoints.xy
    all_confs = results[0].keypoints.conf if results[0].keypoints.conf is not None else None
    
    min_distance = float('inf')
    center_person_idx = 0
    
    for i, kpts in enumerate(all_keypoints):
        kpts_np = kpts.cpu().numpy()
        # 計算該人的中心點（使用髖部中心）
        left_hip = kpts_np[11]
        right_hip = kpts_np[12]
        person_center_x = (left_hip[0] + right_hip[0]) / 2
        person_center_y = (left_hip[1] + right_hip[1]) / 2
        
        # 計算與畫面中心的距離
        distance = np.sqrt((person_center_x - frame_center_x)**2 + 
                          (person_center_y - frame_center_y)**2)
        
        if distance < min_distance:
            min_distance = distance
            center_person_idx = i
    
    keypoints = all_keypoints[center_person_idx].cpu().numpy()
    conf = all_confs[center_person_idx].cpu().numpy() if all_confs is not None else np.ones(17)
    
    return keypoints, conf


def process_video(video_path, pose_model, device):
    """
    處理單一影片，提取骨架資料
    
    包含:
    - One Euro Filter (速度自適應平滑) + Conf Gating
    - Root-Center + Skeleton-Scale Normalize
    
    Returns:
        keypoints: np.array, shape (T, V, C) - 幀數×17關節×2座標
        scores: np.array, shape (T, V) - 幀數×17關節
        img_shape: tuple (H, W)
        total_frames: int
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"無法開啟影片: {video_path}")
        return None, None, None, 0
    
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    dt = 1.0 / fps  # 時間間隔
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 初始化 One Euro Filter
    one_euro_filter = None
    if Config.ENABLE_ONE_EURO_FILTER:
        one_euro_filter = OneEuroFilter(
            min_cutoff=Config.ONE_EURO_MIN_CUTOFF,
            beta=Config.ONE_EURO_BETA,
            d_cutoff=Config.ONE_EURO_D_CUTOFF,
            num_keypoints=17,
            conf_threshold=Config.CONF_GATING_THRESHOLD
        )
    
    all_keypoints = []
    all_scores = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        results = pose_model.predict(
            frame, 
            conf=Config.CONFIDENCE_THRESHOLD, 
            verbose=False, 
            device=device
        )
        
        keypoints, scores = get_center_person(results, w, h)
        
        if keypoints is None:
            # 如果偵測不到人，填充零值
            keypoints = np.zeros((17, 2), dtype=np.float32)
            scores = np.zeros(17, dtype=np.float32)
        
        # === 將無效關節點 (臉部) 的置信度設為 0 ===
        # 只設 score=0，不動座標，避免污染 OneEuro Filter
        for invalid_idx in Config.INVALID_KEYPOINTS:
            scores[invalid_idx] = 0.0
        
        # === One Euro Filter (速度自適應平滑) + Conf Gating ===
        if one_euro_filter is not None:
            keypoints = one_euro_filter.update(keypoints, conf_scores=scores, dt=dt)
        
        # === Root-Center + Skeleton-Scale Normalize ===
        if Config.ENABLE_ROOT_CENTER_NORMALIZE:
            keypoints, _ = root_center_normalize(keypoints, (h, w))
        
        all_keypoints.append(keypoints)
        all_scores.append(scores)
    
    cap.release()
    
    if len(all_keypoints) == 0:
        return None, None, None, 0
    
    keypoints_array = np.array(all_keypoints, dtype=np.float32)  # (T, V, C)
    scores_array = np.array(all_scores, dtype=np.float32)        # (T, V)
    
    return keypoints_array, scores_array, (h, w), len(all_keypoints)


def find_all_videos(root_path, label_root):
    """
    遍歷資料夾找出所有影片並從 Excel 讀取分數
    
    Returns:
        list of dict: [{'path': str, 'name': str, 'label': float}, ...]
    """
    video_list = []
    root = Path(root_path)
    
    # 處理 CG 資料夾
    cg_path = root / "CG"
    if cg_path.exists():
        # Expert
        expert_path = cg_path / "Expert"
        if expert_path.exists():
            for subject_dir in expert_path.iterdir():
                if subject_dir.is_dir():
                    subject_id = subject_dir.name  # 如 E_ID1
                    for exercise_dir in subject_dir.iterdir():
                        if exercise_dir.is_dir() and exercise_dir.name.startswith("Es"):
                            exercise_num = int(exercise_dir.name[2:])  # Es5 -> 5
                            # 取得分數
                            score = get_label_from_excel(label_root, "CG/Expert", subject_id, exercise_num)
                            # 找影片
                            for video_file in exercise_dir.rglob("*.mp4"):
                                video_list.append({
                                    'path': str(video_file),
                                    'name': video_file.stem,
                                    'label': score_to_label(score),
                                    'score': score
                                })
        
        # NotExpert
        not_expert_path = cg_path / "NotExpert"
        if not_expert_path.exists():
            for subject_dir in not_expert_path.iterdir():
                if subject_dir.is_dir():
                    subject_id = subject_dir.name  # 如 NE_ID1
                    for exercise_dir in subject_dir.iterdir():
                        if exercise_dir.is_dir() and exercise_dir.name.startswith("Es"):
                            exercise_num = int(exercise_dir.name[2:])  # Es5 -> 5
                            # 取得分數
                            score = get_label_from_excel(label_root, "CG/NotExpert", subject_id, exercise_num)
                            # 找影片
                            for video_file in exercise_dir.rglob("*.mp4"):
                                video_list.append({
                                    'path': str(video_file),
                                    'name': video_file.stem,
                                    'label': score_to_label(score),
                                    'score': score
                                })
    
    # 處理 GPP 資料夾
    gpp_path = root / "GPP"
    if gpp_path.exists():
        for category in ['BackPain', 'Parkinson', 'Stroke']:
            category_path = gpp_path / category
            if category_path.exists():
                for subject_dir in category_path.iterdir():
                    if subject_dir.is_dir():
                        subject_id = subject_dir.name  # 如 P_ID1, S_ID1, B_ID1
                        for exercise_dir in subject_dir.iterdir():
                            if exercise_dir.is_dir() and exercise_dir.name.startswith("Es"):
                                exercise_num = int(exercise_dir.name[2:])  # Es5 -> 5
                                # 取得分數
                                score = get_label_from_excel(label_root, f"GPP/{category}", subject_id, exercise_num)
                                # 找影片
                                for video_file in exercise_dir.rglob("*.mp4"):
                                    video_list.append({
                                        'path': str(video_file),
                                        'name': video_file.stem,
                                        'label': score_to_label(score),
                                        'score': score
                                    })
    
    return video_list


def create_mmaction2_pkl(video_list, pose_model, device, output_path, train_ratio=0.8):
    """
    建立 mmaction2 格式的 pkl 檔案 (Stratified split by label)
    """
    annotations = []

    # <<< STRATIFIED >>> 用 label 分組收集 video_name
    from collections import defaultdict
    videos_by_label = defaultdict(list)

    print(f"找到 {len(video_list)} 個影片")
    print(f"使用裝置: {device}")
    print("開始處理影片...")

    for video_info in tqdm(video_list, desc="處理影片"):
        video_path = video_info['path']
        video_name = video_info['name']
        label = video_info['label']
        score = video_info['score']

        # 處理影片
        keypoints, scores, img_shape, total_frames = process_video(
            video_path, pose_model, device
        )

        if keypoints is None:
            print(f"跳過影片: {video_name}")
            continue

        # 確保維度是 (M, T, V, C) - M=1 單人
        keypoints = keypoints[np.newaxis, ...]  # (1, T, V, C)
        scores = scores[np.newaxis, ...]        # (1, T, V)

        anno = {
            'path_name': video_path,
            'frame_dir': video_name,
            'label': label,
            'score': score,
            'img_shape': img_shape,
            'original_shape': img_shape,
            'total_frames': total_frames,
            'keypoint': keypoints,
            'keypoint_score': scores
        }
        annotations.append(anno)

        # <<< STRATIFIED >>> 收集到對應 label 的清單
        videos_by_label[label].append(video_name)

    # <<< STRATIFIED >>> 分類後各自 shuffle + split
    random.seed(42)
    train_names = []
    val_names = []

    # 固定 label 順序，避免每次印出的順序不一致
    for lb in sorted(videos_by_label.keys()):
        names = videos_by_label[lb]
        random.shuffle(names)
        n_train = int(len(names) * train_ratio)
        train_names.extend(names[:n_train])
        val_names.extend(names[n_train:])

    result = {
        'split': {
            'train': train_names,
            'val': val_names
        },
        'annotations': annotations
    }

    # 儲存 pkl 檔案
    with open(output_path, 'wb') as f:
        pickle.dump(result, f)

    print(f"\n完成！已儲存至: {output_path}")
    print(f"總共處理 {len(annotations)} 個影片")

    # 顯示分數統計
    all_scores = [anno['score'] for anno in annotations]
    if all_scores:
        print(f"\n分數統計:")
        print(f"  最小分數: {min(all_scores):.2f}")
        print(f"  最大分數: {max(all_scores):.2f}")
        print(f"  平均分數: {np.mean(all_scores):.2f}")
        print(f"  分數為 0 的數量: {sum(1 for s in all_scores if s == 0)} 個")

    # <<< STRATIFIED >>> 印出 train/val class 分佈，確認切得對
    name_to_label = {a['frame_dir']: a['label'] for a in annotations}
    train_labels = [name_to_label[n] for n in train_names if n in name_to_label]
    val_labels = [name_to_label[n] for n in val_names if n in name_to_label]

    print("\n===== Stratified Split Class Counts =====")
    print("Train class counts:", Counter(train_labels))
    print("Val class counts:  ", Counter(val_labels))


def verify_pkl(pkl_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    print(f"\n===== PKL 檔案驗證 =====")
    print(f"檔案路徑: {pkl_path}")

    split_keys = list(data['split'].keys())
    print(f"split keys: {split_keys}")
    for k in split_keys:
        print(f"  {k}: {len(data['split'][k])}")

    print(f"總 annotations 數量: {len(data['annotations'])}")

    if len(data['annotations']) > 0:
        sample = data['annotations'][0]
        print(f"\n範例 annotation:")
        print(f"  frame_dir: {sample['frame_dir']}")
        print(f"  label: {sample['label']}")
        print(f"  score: {sample['score']}")
        print(f"  img_shape: {sample['img_shape']}")
        print(f"  total_frames: {sample['total_frames']}")
        print(f"  keypoint shape: {sample['keypoint'].shape}")
        print(f"  keypoint_score shape: {sample['keypoint_score'].shape}")
        print("class counts:", Counter([a['label'] for a in data['annotations']]))


def main():
    print("=" * 50)
    print("mmaction2 骨架資料輸出工具")
    print("=" * 50)
    
    # 設定 GPU
    device = Config.DEVICE
    print(f"使用裝置: {device}")
    
    # 顯示啟用的功能
    print(f"\n啟用的前處理功能:")
    if Config.ENABLE_ONE_EURO_FILTER:
        print(f"  ✓ One Euro Filter (速度自適應平滑)")
        print(f"    - min_cutoff: {Config.ONE_EURO_MIN_CUTOFF}")
        print(f"    - beta: {Config.ONE_EURO_BETA}")
        print(f"  ✓ Conf Gating (置信度閾值: {Config.CONF_GATING_THRESHOLD})")
    else:
        print(f"  ✗ One Euro Filter (已停用)")
    
    if Config.ENABLE_ROOT_CENTER_NORMALIZE:
        print(f"  ✓ Root-Center + Skeleton-Scale Normalize")
    else:
        print(f"  ✗ Root-Center Normalize (已停用)")
    
    if Config.INVALID_KEYPOINTS:
        invalid_names = [COCO_KEYPOINTS[i] for i in Config.INVALID_KEYPOINTS]
        print(f"  ✓ 無效關節點 (臉部): {Config.INVALID_KEYPOINTS}")
        print(f"    - {invalid_names}")
    print()
    
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    
    # 載入姿態估計模型
    print(f"載入模型: {Config.POSE_MODEL_PATH}")
    pose_model = YOLO(Config.POSE_MODEL_PATH)
    pose_model.to(device)
    
    # 找出所有影片並讀取分數
    video_list = find_all_videos(Config.VIDEO_ROOT, Config.LABEL_ROOT)
    
    if len(video_list) == 0:
        print("找不到任何影片！請檢查路徑設定。")
        return
    
    # 建立 pkl 檔案
    create_mmaction2_pkl(
        video_list=video_list,
        pose_model=pose_model,
        device=device,
        output_path=Config.OUTPUT_PKL_PATH,
        train_ratio=Config.TRAIN_RATIO
    )
    
    # 驗證輸出
    verify_pkl(Config.OUTPUT_PKL_PATH)


if __name__ == "__main__":
    main()
