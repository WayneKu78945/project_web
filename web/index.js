const entryBar = document.querySelector(".entry_bar");

function updateEntryBar() {
  if (window.scrollY > 0) {
    entryBar.classList.add("scrolled");
  } else {
    entryBar.classList.remove("scrolled");
  }
}

window.addEventListener("scroll", updateEntryBar);
updateEntryBar();


const videoUpload = document.getElementById("upload_video");
const maxSize = 150 * 1024 * 1024;
const maxtime = 90;

if (videoUpload) {
  videoUpload.addEventListener("change", function () {
    const file = videoUpload.files[0];

    if (!file) {
      return;
    }

    if (file.size > maxSize) {
      alert("影片太大，請上傳 150MB 以下的影片");
      videoUpload.value = "";
      return;
    }

    if (!file.name.toLowerCase().endsWith(".mp4")) {
      alert("只能上傳 mp4 檔案");
      videoUpload.value = "";
      return;
    }

    const video = document.createElement("video");
    video.preload = "metadata";  //  載入影片的資料

    video.onloadedmetadata = function () {  //  metadata載完之後呼叫這個
      URL.revokeObjectURL(video.src);  //  清掉暫存

      const duration = video.duration;

      if (duration > maxtime) {
        alert("影片太長，請上傳 90 秒以內的影片");
        videoUpload.value = "";
        return;
      }

      uploadFile(file);
    };

    video.src = URL.createObjectURL(file);
  });
}

function uploadFile(file) {
  const formData = new FormData();
  formData.append("video", file);

  fetch("http://127.0.0.1:5000/upload", {
    method: "POST",
    body: formData
  })
  .then(function (response) {
    return response.json();
  })
  .then(function (data) {
    console.log(data);
    alert(data.message);
  })
  .catch(function (error) {
    console.log(error);
    alert("上傳失敗：" + error.message);
  });
}
