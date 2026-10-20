(() => {
  const specs = {
    "SPEC-01": ["軀幹側彎幅度", "側彎幅度符合設定範圍。", "在穩定站姿下增加軀幹側彎幅度，避免用骨盆橫移代替側彎。"],
    "SPEC-03": ["雙臂上舉", "雙手腕維持在同側耳朵上方。", "側彎時保持雙臂上舉，讓每側手腕維持在同側耳朵上方。"],
    "SPEC-04": ["手肘伸展", "側彎過程中雙手肘維持伸展。", "側彎時保持雙手肘伸直，避免手肘彎曲。"],
    "SPEC-05": ["身體朝向", "未偵測到明顯的軀幹旋轉跡象。", "保持正面朝向鏡頭，側彎時避免轉動軀幹。"],
    "SPEC-06": ["骨盆與髖部穩定", "骨盆與髖部位置保持穩定。", "讓骨盆保持居中，避免用髖部橫移或傾斜代替軀幹側彎。"],
    "SPEC-07": ["膝部穩定", "側彎過程中雙膝保持穩定。", "雙膝保持伸展與穩定，避免側彎時同時屈膝下蹲。"],
    "SPEC-08": ["肩部對齊", "雙肩隨軀幹側彎，對齊狀態穩定。", "讓雙肩隨軀幹一起側彎，避免額外扭轉肩部。"],
    "SPEC-09": ["頭部姿勢", "頭部與軀幹維持對齊。", "讓頭部跟隨軀幹側彎，避免頸部額外向另一側傾斜。"],
    "SPEC-10": ["動作控制與回正", "動作平穩，側彎後有回到起始姿勢。", "平穩完成側彎並回到起始姿勢，保持適當速度，避免來回晃動。"]
  };
  const statuses = { Pass: "通過", Warning: "需留意", Fail: "需改善" };
  const corrections = {
    bend_range: "側彎幅度", frontal_alignment: "身體朝向", pelvis: "骨盆位置",
    knees: "膝部穩定", shoulders: "肩部對齊", arms_overhead: "雙臂上舉",
    elbows: "手肘伸展", head: "頭部姿勢", depth: "下蹲深度",
    trunk: "軀幹角度", elbow: "手肘伸展", wrist: "手腕高度"
  };

  function isSideBend(assessment, exercise) {
    if (exercise) return exercise === "side_bend" || exercise === "side_stretch";
    return /Exercise 2|Lateral Tilt/i.test(assessment?.metadata?.exercise || "");
  }

  function directionName(direction) {
    return { left: "左側", right: "右側" }[direction] || "方向未判定";
  }

  function repName(rep) {
    return `第 ${rep.index} 下（${directionName(rep.direction)}）`;
  }

  function sideBendAdvice(assessment) {
    if (!assessment) {
      return [{ title: "尚無側彎評估結果", message: "請重新分析影片以取得姿勢建議。", good: false }];
    }
    const repetitions = assessment.repetitions || [];
    if (!repetitions.length) {
      return [{
        title: "未偵測到完整側彎動作",
        message: "請讓全身與上舉的雙手完整入鏡，從站直開始，完成單側側彎後回正，再重新分析。",
        good: false
      }];
    }
    return Object.entries(specs).filter(([id]) => assessment.specs?.[id]).map(([id, description]) => {
      const result = assessment.specs[id];
      const problems = repetitions.filter(rep =>
        rep.specs?.[id] && rep.specs[id].status !== "Pass"
      );
      const uncertain = problems.filter(rep => rep.specs[id].evaluable === false);
      const evaluated = problems.filter(rep => rep.specs[id].evaluable !== false);
      const good = result.status === "Pass" && !problems.length && result.evaluable !== false;
      let status = statuses[result.status] || "尚未評估";
      if (result.status === "Pass" && problems.length) status = "整體通過，部分次數需留意";
      if (result.evaluable === false) status = "辨識資料不足";
      const messages = [];
      if (evaluated.length) {
        messages.push(`${evaluated.map(repName).join("、")}需調整，共 ${evaluated.length} 下。${description[2]}`);
      }
      if (uncertain.length) {
        messages.push(`${uncertain.map(repName).join("、")}的關鍵點辨識不足，暫無法可靠判定；請確認全身與相關關節完整入鏡。`);
      }
      if (!messages.length) {
        messages.push(good ? description[1] : result.evaluable === false
          ? "關鍵點辨識不足，暫無法可靠判定；請確認全身與相關關節完整入鏡。"
          : description[2]);
      }
      return { title: `${description[0]}｜${status}`, message: messages.join(""), good };
    });
  }

  function updateSummary(assessment, sideBend) {
    const container = document.getElementById("side_bend_summary");
    if (!container) return;
    container.hidden = !sideBend;
    if (!sideBend) return;
    const repetitions = assessment?.repetitions || [];
    const values = {
      side_bend_total_count: assessment ? repetitions.length : "--",
      side_bend_left_count: assessment ? repetitions.filter(rep => rep.direction === "left").length : "--",
      side_bend_right_count: assessment ? repetitions.filter(rep => rep.direction === "right").length : "--",
      side_bend_rep_directions: repetitions.length
        ? repetitions.map(repName).join("、") : "尚無完整側彎動作紀錄"
    };
    Object.entries(values).forEach(([id, value]) => {
      const field = document.getElementById(id);
      if (field) field.textContent = value;
    });
  }

  function render(assessment, exercise, list) {
    const sideBend = isSideBend(assessment, exercise);
    updateSummary(assessment, sideBend);
    if (!sideBend) return false;
    if (!list) return true;
    list.replaceChildren();
    sideBendAdvice(assessment).forEach(advice => {
      const item = document.createElement("div");
      const icon = document.createElement("div");
      const content = document.createElement("div");
      const title = document.createElement("strong");
      const message = document.createElement("p");
      item.className = advice.good ? "advice-item advice-good" : "advice-item";
      icon.className = "advice-icon";
      icon.textContent = advice.good ? "✓" : "!";
      content.className = "advice-content";
      title.textContent = advice.title;
      message.textContent = advice.message;
      content.append(title, message);
      item.append(icon, content);
      list.appendChild(item);
    });
    return true;
  }

  window.exerciseFeedback = {
    isSideBend, directionName, sideBendAdvice, render,
    correctionName: label => corrections[label] || "姿勢調整",
    phaseText(rep, assessment, exercise) {
      if (exercise === "plank") return "平板支撐校正姿勢";
      const sideBend = isSideBend(assessment, exercise);
      if (!rep) return sideBend ? "側彎校正姿勢" : "深蹲校正姿勢";
      return sideBend ? `${repName(rep)}側彎校正` : `第 ${rep.index} 下深蹲校正`;
    }
  };
})();
