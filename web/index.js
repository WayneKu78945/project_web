/*const entryBar = document.querySelector(".entry_bar");

function updateEntryBar() {
  if (!entryBar) {
    return;
  }

  if (window.scrollY > 0) {
    entryBar.classList.add("scrolled");
  } else {
    entryBar.classList.remove("scrolled");
  }
}

window.addEventListener("scroll", updateEntryBar);
updateEntryBar();*/

const videoUpload = document.getElementById("upload_video");
const maxSize = 150 * 1024 * 1024;
const maxTime = 90;
const uploadPanel = document.getElementById("upload_panel");
const uploadLoadingFilename = document.getElementById("upload_loading_filename");
const uploadAgain = document.getElementById("upload_again");
const poseUploadAgain = document.getElementById("pose_upload_again");
const adviceList = document.getElementById("advice_list");

const resultFields = {
  filename: document.getElementById("result_filename"),
  score: document.getElementById("result_score"),
  label: document.getElementById("result_label"),
  size: document.getElementById("result_size"),
  duration: document.getElementById("result_duration"),
  confidence: document.getElementById("result_confidence"),
  frames: document.getElementById("result_frames"),
  model: document.getElementById("result_model"),
  probLow: document.getElementById("prob_low"),
  probMid: document.getElementById("prob_mid"),
  probHigh: document.getElementById("prob_high")
};

function getSelectedModelSize() {
  const selected = document.querySelector("input[name='pose_model_size']:checked");
  return selected ? selected.value : "large";
}

function normalizeExercise(exercise) {
  return exercise === "side_stretch" ? "side_bend" : exercise;
}

function getSelectedExercise() {
  const selected = document.querySelector(
    ".upload-exercise-card.is-selected, .realtime-exercise-card.is-selected"
  );
  const exercise = normalizeExercise(
    selected?.dataset.exercise || new URLSearchParams(window.location.search).get("exercise")
  );
  return ["squat", "side_bend", "plank"].includes(exercise) ? exercise : "squat";
}

function setUploadState(state) {
  if (!uploadPanel) {
    return;
  }

  uploadPanel.classList.toggle("is-loading", state === "loading");
  uploadPanel.classList.toggle("has-result", state === "result");
}

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024) {
    return (bytes / 1024 / 1024).toFixed(1) + " MB";
  }
  if (bytes >= 1024) {
    return (bytes / 1024).toFixed(1) + " KB";
  }
  return bytes + " B";
}

function formatDuration(seconds) {
  const safeSeconds = Number.isFinite(seconds) ? seconds : 0;
  const minutes = Math.floor(safeSeconds / 60);
  const remainSeconds = Math.round(safeSeconds % 60);
  return minutes + ":" + String(remainSeconds).padStart(2, "0");
}

function formatPercent(value) {
  if (value == null) return "--";
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) {
    return "--";
  }
  return (numeric * 100).toFixed(1) + "%";
}

function formatScore(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? String(Number(value.toFixed(2)))
    : "--";
}

function updatePlankScoreNotice(exercise) {
  const isPlank = exercise === "plank";
  const notice = document.getElementById("plank_score_notice");
  const probabilities = document.getElementById("classification_probabilities");
  if (notice) notice.hidden = !isPlank;
  if (probabilities) probabilities.hidden = isPlank;
}

function createAdviceItem(title, message, isGood) {
  const item = document.createElement("div");
  const icon = document.createElement("div");
  const content = document.createElement("div");
  const heading = document.createElement("strong");
  const paragraph = document.createElement("p");

  item.className = isGood ? "advice-item advice-good" : "advice-item";
  icon.className = "advice-icon";
  icon.textContent = isGood ? "✓" : "!";
  content.className = "advice-content";
  heading.textContent = title;
  paragraph.textContent = message;

  content.append(heading, paragraph);
  item.append(icon, content);

  return item;
}

function renderAdvice(assessment, exercise) {
  if (window.exerciseFeedback?.render(assessment, exercise, adviceList)) return;
  if (!adviceList) {
    return;
  }

  adviceList.innerHTML = "";

  const notes = assessment?.summary?.notes || [];

  if (notes.length === 0) {
    adviceList.appendChild(
      createAdviceItem(
        "目前沒有偵測到明顯問題",
        "請繼續保持穩定的動作與節奏。",
        true
      )
    );
    return;
  }

  summarizeAdviceNotes(notes).forEach(function (advice) {
    adviceList.appendChild(createAdviceItem(advice.title, advice.message, false));
  });
}

function getAdviceRepNumbers(note) {
  const match = String(note).match(/^Reps?\s+([\d,\s]+):/i);
  if (!match) {
    return [];
  }

  return match[1]
    .split(",")
    .map(function (rep) {
      return Number(rep.trim());
    })
    .filter(function (rep) {
      return Number.isInteger(rep) && rep > 0;
    });
}

function summarizeAdviceNotes(notes) {
  const groups = new Map();

  notes.forEach(function (note) {
    const advice = convertNoteToAdvice(note);
    const existing = groups.get(advice.key);

    if (existing) {
      existing.reps.push(...advice.reps);
      existing.hasOverall = existing.hasOverall || advice.hasOverall;
      return;
    }

    groups.set(advice.key, {
      title: advice.title,
      message: advice.message,
      reps: advice.reps.slice(),
      hasOverall: advice.hasOverall
    });
  });

  return Array.from(groups.values()).map(function (group) {
    return {
      title: group.title,
      message: formatAdviceSummary(group.reps, group.hasOverall) + group.message
    };
  });
}

function formatAdviceSummary(reps, hasOverall) {
  const uniqueReps = Array.from(new Set(reps)).sort(function (a, b) {
    return a - b;
  });

  if (uniqueReps.length > 0) {
    const scopeText = hasOverall ? "與整段影片" : "";

    return (
      "第 " +
      uniqueReps.join("、") +
      " 下" +
      scopeText +
      "出現此問題，共 " +
      uniqueReps.length +
      " 下。"
    );
  }

  if (hasOverall) {
    return "整段影片出現此問題。";
  }

  return "";
}

function removeAdviceRepPrefix(note) {
  return String(note).replace(/^Reps?\s+[\d,\s]+:\s*/i, "");
}

function convertNoteToAdvice(note) {
  const reps = getAdviceRepNumbers(note);
  const cleanNote = removeAdviceRepPrefix(note);
  const text = cleanNote.toLowerCase();
  const hasOverall = reps.length === 0;

  if (text.includes("below target depth")) {
    return {
      key: "below_target_depth",
      title: "下蹲深度不足",
      message: "建議下蹲時再降低臀部位置，讓膝關節達到較完整的彎曲幅度。",
      reps: reps,
      hasOverall: hasOverall
    };
  }

  if (text.includes("exceeded target depth")) {
    return {
      key: "exceeded_target_depth",
      title: "下蹲深度過深",
      message: "建議控制下蹲深度，避免幅度過深時影響穩定性。",
      reps: reps,
      hasOverall: hasOverall
    };
  }

  if (text.includes("trunk forward tilt")) {
    return {
      key: "trunk_forward_tilt",
      title: "上半身前傾過多",
      message: "建議下蹲時保持胸口抬起並收緊核心，避免身體過度向前傾。",
      reps: reps,
      hasOverall: hasOverall
    };
  }

  if (text.includes("wrist is not held near shoulder level")) {
    return {
      key: "wrist_shoulder_level",
      title: "手臂位置需要調整",
      message: "建議保持手腕接近肩膀高度，讓上半身姿勢更加穩定。",
      reps: reps,
      hasOverall: hasOverall
    };
  }

  if (text.includes("elbow is not extended")) {
    return {
      key: "elbow_extension",
      title: "手肘沒有完全伸展",
      message: "建議動作過程中將手肘伸直，維持較穩定的手臂姿勢。",
      reps: reps,
      hasOverall: hasOverall
    };
  }

  if (text.includes("rhythm variability is high")) {
    return {
      key: "rhythm_variability",
      title: "動作節奏不穩定",
      message: "建議維持較一致的下蹲與起身速度，避免忽快忽慢。",
      reps: reps,
      hasOverall: hasOverall
    };
  }

  if (text.includes("camera") || text.includes("keypoint")) {
    return {
      key: "pose_detection",
      title: "姿勢辨識不完整",
      message: "建議確認身體完整出現在畫面中，並避免遮擋關節位置。",
      reps: reps,
      hasOverall: hasOverall
    };
  }

  return {
    key: "motion_note:" + cleanNote,
    title: "動作提醒",
    message: cleanNote,
    reps: reps,
    hasOverall: hasOverall
  };
}

function renderResult(data, file, duration) {
  if (!uploadPanel) {
    return;
  }

  resultFields.filename.textContent = file.name;
  resultFields.score.textContent = formatScore(data.score);
  resultFields.label.textContent = data.predicted_label_name ?? "--";
  resultFields.size.textContent = formatBytes(file.size);
  resultFields.duration.textContent = formatDuration(duration);
  resultFields.confidence.textContent = formatPercent(data.confidence);
  resultFields.frames.textContent = data.total_frames ?? "--";
  resultFields.model.textContent = data.pose_model_size ?? getSelectedModelSize();
  resultFields.probLow.textContent = formatPercent(data.probabilities && data.probabilities.low);
  resultFields.probMid.textContent = formatPercent(data.probabilities && data.probabilities.mid);
  resultFields.probHigh.textContent = formatPercent(data.probabilities && data.probabilities.high);
  updatePlankScoreNotice(data.exercise);
  renderAdvice(data.assessment, data.exercise);

  setUploadState("result");
  window.poseVisualizer?.setAnimation(
    data.pose_animation,
    data.corrected_pose,
    data.assessment,
    undefined,
    data.exercise
  );
}

function chooseAnotherUpload() {
  if (!videoUpload) {
    return;
  }

  videoUpload.value = "";
  setUploadState("idle");
  videoUpload.click();
}

[uploadAgain, poseUploadAgain].forEach(function (button) {
  button?.addEventListener("click", chooseAnotherUpload);
});

if (videoUpload) {
  videoUpload.addEventListener("change", function () {
    const file = videoUpload.files[0];

    if (!file) {
      return;
    }

    if (file.size > maxSize) {
      alert("Please upload an mp4 file smaller than 150 MB.");
      videoUpload.value = "";
      return;
    }

    if (!file.name.toLowerCase().endsWith(".mp4")) {
      alert("Only mp4 files are accepted.");
      videoUpload.value = "";
      return;
    }

    const video = document.createElement("video");
    video.preload = "metadata";
    video.onloadedmetadata = function () {
      URL.revokeObjectURL(video.src);

      if (video.duration > maxTime) {
        alert("Please upload a video shorter than 90 seconds.");
        videoUpload.value = "";
        return;
      }

      uploadFile(file, video.duration);
    };

    video.src = URL.createObjectURL(file);
  });
}

function uploadFile(file, duration) {
  const formData = new FormData();
  formData.append("video", file);
  formData.append("model_size", getSelectedModelSize());
  formData.append("exercise", getSelectedExercise());

  setUploadState("loading");
  if (uploadLoadingFilename) {
    uploadLoadingFilename.textContent = file.name;
  }

  fetch("/upload", {
    method: "POST",
    body: formData
  })
    .then(function (response) {
      return response.json().then(function (data) {
        if (!response.ok) {
          throw new Error(data.error || data.message || "Upload failed.");
        }
        return data;
      });
    })
    .then(function (data) {
      console.log(data);
      renderResult(data, file, duration);
    })
    .catch(function (error) {
      console.log(error);
      setUploadState("idle");
      alert("Upload or inference failed: " + error.message);
    });
}


// Scroll Animation
const revealElements = document.querySelectorAll(".reveal");

function revealOnScroll() {
  for (let i = 0; i < revealElements.length; i++) {
    const windowHeight = window.innerHeight;
    const elementTop = revealElements[i].getBoundingClientRect().top;
    const elementBottom = revealElements[i].getBoundingClientRect().bottom;
    const revealPoint = 120;

    if (elementTop < windowHeight - revealPoint && elementBottom > revealPoint) {
      revealElements[i].classList.add("active");
    } else {
      revealElements[i].classList.remove("active");
    }
  }
}

window.addEventListener("scroll", revealOnScroll);
revealOnScroll();


/* =========================
   手機版
========================= */

const menuToggle = document.querySelector(".menu-toggle");
const navLinks = document.querySelector(".nav_links");

if (menuToggle && navLinks) {

  menuToggle.addEventListener("click", function () {

    menuToggle.classList.toggle("active");
    navLinks.classList.toggle("open");

    const isOpen = navLinks.classList.contains("open");

    menuToggle.setAttribute(
      "aria-expanded",
      isOpen
    );

    menuToggle.setAttribute(
      "aria-label",
      isOpen ? "關閉選單" : "開啟選單"
    );

  });

}
