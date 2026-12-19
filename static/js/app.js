// Global variables
let video = null
let canvas = null
let ctx = null
let stream = null
let captureMode = "attendance"
let capturedPhotos = []
let isProcessing = false
let videoStream = null;


// Initialize on page load
document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("startCameraBtn").addEventListener("click", startCamera);
    document.getElementById("stopCameraBtn").addEventListener("click", stopCamera);

    video = document.getElementById("video")
    canvas = document.getElementById("canvas")
    ctx = canvas.getContext("2d")

    // Initialize camera

    // Setup event listeners
    setupEventListeners()

    // Start face detection loop if in attendance mode
    if (captureMode === "attendance") {
        startAttendanceMode()
    }

    // ✔ Tambahkan ini
    const uploadBtn = document.getElementById("uploadPhotoBtn");
    const uploadInput = document.getElementById("uploadPhotoInput");

    uploadBtn.addEventListener("click", () => {
        uploadInput.click();
    });

    uploadInput.addEventListener("change", onUploadPhoto);
});

// Ketika tombol diklik → buka file picker
document.getElementById("uploadPhotoBtn").addEventListener("click", () => {
    document.getElementById("uploadPhotoInput").click();
});

// Ketika foto dipilih → kirim ke backend
document.getElementById("uploadPhotoInput").addEventListener("change", async function() {
    const file = this.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = async () => {
        const base64Image = reader.result;

        const response = await fetch("/api/recognize_photo", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image: base64Image })
        });

        const data = await response.json();
        
        if (data.success) {
            alert(`Absensi berhasil!\nNama: ${data.user.fullname}\nConfidence: ${data.confidence}`);
        } else {
            alert("Gagal: " + data.message);
        }
    };

    reader.readAsDataURL(file);
});

async function onUploadPhoto(e) {
    const file = e.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = async () => {
        const base64Image = reader.result;

        const response = await fetch("/api/recognize_photo", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image: base64Image })
        });

        const data = await response.json();

        if (data.success) {
            alert(`Absensi berhasil!\nNama: ${data.user.fullname}\nConfidence: ${data.confidence}`);
        } else {
            alert("Gagal: " + data.message);
        }
    };

    reader.readAsDataURL(file);
}


async function startCamera() {
    try {
        videoStream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480 }
        });
        video.srcObject = videoStream;

        document.getElementById("startCameraBtn").disabled = true;
        document.getElementById("stopCameraBtn").disabled = false;

        document.getElementById("cameraStatus").textContent = "Kamera aktif";
    } catch (error) {
        console.error("Tidak dapat mengakses kamera:", error);
        document.getElementById("cameraStatus").textContent = "Gagal menyalakan kamera";
    }
}

function stopCamera() {
    if (videoStream) {
        videoStream.getTracks().forEach(track => track.stop());
        video.srcObject = null;
        videoStream = null;

        document.getElementById("startCameraBtn").disabled = false;
        document.getElementById("stopCameraBtn").disabled = true;

        document.getElementById("cameraStatus").textContent = "Kamera dimatikan";
    }
}


function setupEventListeners() {
  // Mode switching
  document.getElementById("attendanceBtn").addEventListener("click", () => {
    switchMode("attendance")
  })

  document.getElementById("registerBtn").addEventListener("click", () => {
    switchMode("register")
  })

  // Registration form
  document.getElementById("startCaptureBtn").addEventListener("click", startPhotoCapture)
  document.getElementById("registrationForm").addEventListener("submit", submitRegistration)
}

async function initCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: 1280,
        height: 720,
        facingMode: "user",
      },
    })

    video.srcObject = stream

    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
      updateStatus("Kamera aktif", "success")
    }
  } catch (error) {
    console.error("Error accessing camera:", error)
    updateStatus("Gagal mengakses kamera", "error")
    showNotification("Gagal mengakses kamera. Pastikan izin kamera diberikan.", "error")
  }
}

function switchMode(mode) {
  captureMode = mode

  // Update button states
  document.getElementById("attendanceBtn").classList.toggle("active", mode === "attendance")
  document.getElementById("registerBtn").classList.toggle("active", mode === "register")

  // Show/hide content
  document.getElementById("attendanceMode").classList.toggle("active", mode === "attendance")
  document.getElementById("registerMode").classList.toggle("active", mode === "register")

  // Reset states
  if (mode === "attendance") {
    startAttendanceMode()
    document.getElementById("resultCard").style.display = "none"
  } else {
    capturedPhotos = []
    updateCaptureCount()
    document.getElementById("capturePreview").innerHTML = ""
    document.getElementById("submitRegBtn").disabled = true
  }
}

let attendanceLoopActive = false;

function startAttendanceMode() {
  if (attendanceLoopActive) return;
  attendanceLoopActive = true;
  (async function loop() {
    while (captureMode === "attendance" && attendanceLoopActive) {
      if (!isProcessing && video.readyState === 4) {
        await detectAndRecognize();
      }
      // delay 2000ms between attempts
      await new Promise((r) => setTimeout(r, 2000));
    }
  })();
}

function stopAttendanceMode() {
  attendanceLoopActive = false;
}


async function detectAndRecognize() {
  if (isProcessing) return

  isProcessing = true
  showLoading(true)

  try {
    // Capture frame
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    const frameData = canvas.toDataURL("image/jpeg", 0.8)

    // Send to server for recognition
    const response = await fetch("/api/recognize", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ frame: frameData }),
    })

    const result = await response.json()

    if (result.success) {
      // Recognition successful
      showResult({
        success: true,
        title: "Absensi Berhasil!",
        message: result.message,
        details: {
          NIM: result.user.nim,
          Nama: result.user.fullname,
          Confidence: result.confidence + "%",
          Waktu: new Date().toLocaleString("id-ID"),
        },
      })

      updateStatus("Wajah dikenali", "success")
      document.getElementById("faceDetected").textContent = "Ya"
    } else {
      // Recognition failed
      if (result.warning === "low_light") {
        updateStatus("Pencahayaan kurang", "warning")
        document.getElementById("lightingStatus").textContent = "Kurang"
      } else if (result.warning === "no_face") {
        updateStatus("Wajah tidak terdeteksi", "warning")
        document.getElementById("faceDetected").textContent = "Tidak"
      } else {
        updateStatus("Wajah tidak dikenali", "warning")
        document.getElementById("faceDetected").textContent = "Ya (Tidak Dikenali)"
      }

      showNotification(result.message, "warning")
    }
  } catch (error) {
    console.error("Recognition error:", error)
    showNotification("Terjadi kesalahan saat mengenali wajah", "error")
  } finally {
    isProcessing = false
    showLoading(false)
  }
}

async function startPhotoCapture() {
  capturedPhotos = []
  updateCaptureCount()
  document.getElementById("capturePreview").innerHTML = ""
  document.getElementById("startCaptureBtn").disabled = true

  showNotification("Mulai mengambil foto...", "info")

  for (let i = 0; i < 5; i++) {
    await new Promise((resolve) => setTimeout(resolve, 1000))

    // Capture photo
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    const photoData = canvas.toDataURL("image/jpeg", 0.8)
    capturedPhotos.push(photoData)

    // Show preview
    const img = document.createElement("img")
    img.src = photoData
    img.className = "capture-thumbnail"
    document.getElementById("capturePreview").appendChild(img)

    updateCaptureCount()
  }

  showNotification("Semua foto berhasil diambil!", "success")
  document.getElementById("startCaptureBtn").disabled = false
  document.getElementById("submitRegBtn").disabled = false
}

async function submitRegistration(e) {
  e.preventDefault()

  const nim = document.getElementById("nim").value
  const fullname = document.getElementById("fullname").value

  if (capturedPhotos.length < 5) {
    showNotification("Silakan ambil 5 foto terlebih dahulu", "error")
    return
  }

  showLoading(true)

  try {
    const response = await fetch("/api/register_face", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        nim: nim,
        fullname: fullname,
        photos: capturedPhotos,
      }),
    })

    const result = await response.json()

    if (result.success) {
      showNotification(result.message, "success")

      // Reset form
      document.getElementById("registrationForm").reset()
      capturedPhotos = []
      updateCaptureCount()
      document.getElementById("capturePreview").innerHTML = ""
      document.getElementById("submitRegBtn").disabled = true
    } else {
      showNotification(result.message, "error")
    }
  } catch (error) {
    console.error("Registration error:", error)
    showNotification("Terjadi kesalahan saat mendaftar", "error")
  } finally {
    showLoading(false)
  }
}

function updateCaptureCount() {
  document.getElementById("captureCount").textContent = `${capturedPhotos.length}/5`
}

function showResult(data) {
  const resultCard = document.getElementById("resultCard")
  const resultIcon = document.getElementById("resultIcon")
  const resultTitle = document.getElementById("resultTitle")
  const resultMessage = document.getElementById("resultMessage")
  const resultDetails = document.getElementById("resultDetails")

  resultIcon.innerHTML = data.success
    ? '<svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>'
    : '<svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2"><circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line></svg>'

  resultTitle.textContent = data.title
  resultMessage.textContent = data.message

  if (data.details) {
    let detailsHTML = '<div class="details-grid">'
    for (const [key, value] of Object.entries(data.details)) {
      detailsHTML += `
                <div class="detail-item">
                    <span class="detail-label">${key}:</span>
                    <span class="detail-value">${value}</span>
                </div>
            `
    }
    detailsHTML += "</div>"
    resultDetails.innerHTML = detailsHTML
  } else {
    resultDetails.innerHTML = ""
  }

  resultCard.style.display = "block"

  // Auto hide after 5 seconds
  setTimeout(() => {
    resultCard.style.display = "none"
  }, 5000)
}

function updateStatus(message, type) {
  const statusElement = document.getElementById("cameraStatus")
  statusElement.textContent = message
  statusElement.className = `value status-${type}`
}

function showLoading(show) {
  document.getElementById("loadingSpinner").style.display = show ? "flex" : "none"
}

function showNotification(message, type) {
  const notification = document.getElementById("notification")
  notification.textContent = message
  notification.className = `notification notification-${type} show`

  setTimeout(() => {
    notification.classList.remove("show")
  }, 3000)
}
