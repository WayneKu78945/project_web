(() => {
  const userCanvas = document.getElementById("pose_user_canvas");
  const analysisCanvas = document.getElementById("pose_analysis_canvas");
  const userEmpty = document.getElementById("pose_user_empty");
  const analysisEmpty = document.getElementById("pose_analysis_empty");
  const phase = document.getElementById("pose_analysis_phase");
  const toggle = document.getElementById("pose_animation_toggle");
  const status = document.getElementById("pose_playback_status");
  const userBadge = document.getElementById("pose_camera_badge");
  const analysisBadge = document.getElementById("pose_analysis_badge");
  const userCaption = document.getElementById("pose_user_caption");
  const analysisCaption = document.getElementById("pose_analysis_caption");
  if (!userCanvas || !analysisCanvas) return;

  const edges = [
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12], [11, 13], [13, 15],
    [12, 14], [14, 16]
  ];
  let animation = null;
  let correctedPose = null;
  let assessment = null;
  let exercise = null;
  let userBounds = null;
  let correctedBounds = null;
  let elapsed = 0;
  let previousTime = 0;
  let paused = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function fitCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    const pixelWidth = Math.max(1, Math.round(rect.width * ratio));
    const pixelHeight = Math.max(1, Math.round(rect.height * ratio));
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    return { ctx, width: rect.width, height: rect.height };
  }

  function findBounds(sequence, confidence) {
    const xs = [];
    const ys = [];
    sequence.forEach((points, frameIndex) => {
      points.forEach(([x, y], joint) => {
        if (joint < 5 || Number(confidence[frameIndex][joint]) < 0.3) return;
        if (!Number.isFinite(x) || !Number.isFinite(y)) return;
        xs.push(x);
        ys.push(y);
      });
    });
    if (xs.length < 6) return null;
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const marginX = Math.max(20, (maxX - minX) * 0.18);
    const marginY = Math.max(20, (maxY - minY) * 0.18);
    return [minX - marginX, minY - marginY, maxX + marginX, maxY + marginY];
  }

  function drawFigure(canvas, points, confidence, color, figureBounds, side = null) {
    const { ctx, width, height } = fitCanvas(canvas);
    ctx.clearRect(0, 0, width, height);
    if (!points || !figureBounds) return;
    const [minX, minY, maxX, maxY] = figureBounds;
    const scale = Math.min((width - 30) / (maxX - minX), (height - 30) / (maxY - minY));
    const left = (width - (maxX - minX) * scale) / 2;
    const top = (height - (maxY - minY) * scale) / 2;
    const mapped = points.map(([x, y]) => [left + (x - minX) * scale, top + (y - minY) * scale]);
    const visible = index => Number(confidence[index]) >= 0.3 &&
      Number.isFinite(points[index]?.[0]) && Number.isFinite(points[index]?.[1]) &&
      Number.isFinite(mapped[index]?.[0]) && Number.isFinite(mapped[index]?.[1]);
    const selected = side === "left" ? new Set([5, 7, 9, 11, 13, 15]) :
      side === "right" ? new Set([6, 8, 10, 12, 14, 16]) : null;

    ctx.lineCap = "round";
    if (selected) {
      const [shoulder, hip, ankle] = side === "left" ? [5, 11, 15] : [6, 12, 16];
      if (visible(shoulder) && visible(ankle)) {
        ctx.strokeStyle = "#55a0b9";
        ctx.lineWidth = 2;
        ctx.setLineDash([8, 6]);
        ctx.beginPath();
        ctx.moveTo(...mapped[shoulder]);
        ctx.lineTo(...mapped[ankle]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Show the hip's distance from the shoulder-to-ankle baseline.
        const [sx, sy] = mapped[shoulder];
        const dx = mapped[ankle][0] - sx, dy = mapped[ankle][1] - sy;
        const lengthSquared = dx * dx + dy * dy;
        if (visible(hip) && lengthSquared > 1e-9) {
          const t = ((mapped[hip][0] - sx) * dx + (mapped[hip][1] - sy) * dy) / lengthSquared;
          ctx.beginPath();
          ctx.moveTo(...mapped[hip]);
          ctx.lineTo(sx + t * dx, sy + t * dy);
          ctx.stroke();
        }
      }
    }

    // Draw the other side first so the assessed side stays visible on top.
    const layers = selected ? [false, true] : [true];
    layers.forEach(active => {
      ctx.strokeStyle = active ? color : "#cdcfca";
      ctx.lineWidth = active ? 7 : 2;
      ctx.beginPath();
      edges.forEach(([a, b]) => {
        if (!visible(a) || !visible(b)) return;
        if (selected && (selected.has(a) && selected.has(b)) !== active) return;
        ctx.moveTo(mapped[a][0], mapped[a][1]);
        ctx.lineTo(mapped[b][0], mapped[b][1]);
      });
      ctx.stroke();
    });

    // Infer a simple head from the shoulders and hips for a consistent stick figure.
    if (visible(5) && visible(6) && visible(11) && visible(12)) {
      const x = (mapped[5][0] + mapped[6][0]) / 2;
      const shoulderY = (mapped[5][1] + mapped[6][1]) / 2;
      const hipY = (mapped[11][1] + mapped[12][1]) / 2;
      const radius = Math.max(8, Math.min(18, Math.abs(hipY - shoulderY) * 0.18));
      ctx.beginPath();
      ctx.arc(x, shoulderY - radius * 1.65, radius, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    }

    ctx.fillStyle = "#fff";
    ctx.lineWidth = 2;
    layers.forEach(active => {
      ctx.strokeStyle = active ? color : "#bebeb9";
      mapped.forEach(([x, y], index) => {
        if (index < 5 || !visible(index)) return;
        if (selected && selected.has(index) !== active) return;
        ctx.beginPath();
        ctx.arc(x, y, active ? 4 : 3, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      });
    });
  }

  function draw() {
    if (!animation || !correctedPose) {
      drawFigure(userCanvas, null, null, "#587b77", null);
      drawFigure(analysisCanvas, null, null, "#638267", null);
      return;
    }
    const frames = animation.frames;
    const fps = Math.max(1, Number(animation.fps) || 30);
    const duration = (frames[frames.length - 1] + 1) / fps * 1000;
    const currentFrame = Math.min(frames[frames.length - 1],
      Math.floor((elapsed % (duration + 450)) / 1000 * fps));
    let index = 0;
    while (index + 1 < frames.length && frames[index + 1] <= currentFrame) index += 1;
    // Assessment frames use source-video indices, not the sampled animation index.
    const isPlank = exercise === "plank";
    const frame = frames[index];
    const userSide = isPlank ? assessment?.frames?.[frame]?.side ||
      assessment?.metadata?.selected_side : null;
    const correctedAssessment = correctedPose.corrected_assessment;
    const correctedSide = isPlank ? correctedAssessment?.frames?.[frame]?.side ||
      correctedAssessment?.metadata?.selected_side || correctedPose.selected_side || userSide : null;
    drawFigure(userCanvas, animation.raw[index], animation.confidence[index], "#587b77", userBounds, userSide);
    drawFigure(analysisCanvas, correctedPose.keypoints[index], correctedPose.confidence[index], "#638267", correctedBounds, correctedSide);
    const rep = assessment?.repetitions?.find(item =>
      frames[index] >= item.start_frame && frames[index] <= item.end_frame
    );
    phase.textContent = window.exerciseFeedback?.phaseText(rep, assessment, exercise) || "校正姿勢";
  }

  function animate(time) {
    if (!paused && previousTime) elapsed += Math.min(time - previousTime, 100);
    previousTime = time;
    draw();
    window.requestAnimationFrame(animate);
  }

  function clear() {
    animation = null;
    correctedPose = null;
    assessment = null;
    exercise = null;
    userBounds = null;
    correctedBounds = null;
    userEmpty.hidden = false;
    analysisEmpty.hidden = false;
    phase.hidden = true;
    toggle.disabled = true;
    userBadge.textContent = "等待分析";
    analysisBadge.textContent = "等待校正";
    userCaption.textContent = "使用者骨架會在影片分析後顯示。";
    analysisCaption.textContent = "等待演算法根據使用者座標產生校正骨架。";
    draw();
  }

  window.poseVisualizer = {
    setCameraActive() {
      clear();
      status.textContent = "相機已開啟，正在等待第一段影片的分析結果。";
    },
    setAnimation(data, corrected, resultAssessment, clipNumber, resultExercise) {
      if (!data || !Array.isArray(data.frames) || !data.frames.length ||
          !Array.isArray(data.raw) || !Array.isArray(data.confidence) ||
          !corrected || !Array.isArray(corrected.keypoints) ||
          !Array.isArray(corrected.confidence) ||
          corrected.keypoints.length !== data.frames.length) {
        clear();
        status.textContent = "這段影片缺少使用者骨架或校正資料。";
        return;
      }
      animation = data;
      correctedPose = corrected;
      assessment = resultAssessment;
      exercise = resultExercise;
      const sharedBounds = findBounds(
        data.raw.concat(corrected.keypoints),
        data.confidence.concat(corrected.confidence)
      );
      userBounds = sharedBounds;
      correctedBounds = sharedBounds;
      elapsed = 0;
      paused = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      toggle.disabled = !userBounds && !correctedBounds;
      toggle.textContent = paused ? "播放重播" : "暫停重播";
      toggle.setAttribute("aria-pressed", String(paused));
      userEmpty.hidden = Boolean(userBounds);
      analysisEmpty.hidden = Boolean(correctedBounds);
      phase.hidden = !correctedBounds;
      const isLiveClip = Number.isInteger(clipNumber) && clipNumber > 0;
      userBadge.textContent = userBounds
        ? (isLiveClip ? `第 ${clipNumber} 段動作` : "上傳影片")
        : "骨架不清楚";
      const applied = corrected.corrections_applied || [];
      const remaining = corrected.remaining_violations || [];
      analysisBadge.textContent = remaining.length ? "仍需調整" :
        applied.length ? `已調整 ${applied.length} 項` : "姿勢保留";
      userCaption.textContent = isLiveClip
        ? `第 ${clipNumber} 段影片的原始偵測骨架。`
        : "上傳影片的原始偵測骨架。";
      analysisCaption.textContent = applied.length
        ? `已調整項目：${applied.map(label => window.exerciseFeedback?.correctionName(label) || "姿勢調整").join("、")}。${remaining.length ? `仍有 ${remaining.length} 項需調整。` : "已進入評估範圍。"}`
        : remaining.length
          ? `這段動作仍有 ${remaining.length} 項需調整，請參考改善建議再次練習。`
          : "這段動作沒有需要校正的違規項目，骨架座標保持原樣。";
      status.textContent = isLiveClip
        ? `同步重播第 ${clipNumber} 段使用者動作與校正動作；下一段分析完成後會更新。`
        : "同步重播上傳影片的原始動作與校正後動作。";
      if (exercise === "plank") {
        status.textContent += "深色為主要評估側，淺灰色為另一側，虛線為肩膀至腳踝的參考線。";
      }
      draw();
    }
  };

  toggle.addEventListener("click", () => {
    if (!correctedPose || (!userBounds && !correctedBounds)) return;
    paused = !paused;
    toggle.textContent = paused ? "播放重播" : "暫停重播";
    toggle.setAttribute("aria-pressed", String(paused));
  });
  window.addEventListener("resize", draw);
  window.requestAnimationFrame(animate);
})();
