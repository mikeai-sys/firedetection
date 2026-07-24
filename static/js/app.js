/**
 * FireSentinel — Fire Detection Web Application
 * Frontend JavaScript for camera, photo, and video processing tabs.
 *
 * Uses MJPEG streaming for live camera, REST APIs for photo/video uploads.
 */

// ═══════════════════════════════════════════════════════════════
// State
// ═══════════════════════════════════════════════════════════════

const STATE = {
    cameraActive: false,
    cameraPollInterval: null,
    videoPollInterval: null,
    videoFileId: null,
    currentTab: 'camera',
    // Phone camera state
    phoneCameraActive: false,
    phoneCameraStream: null,
    phoneCameraInterval: null,
    phoneFramePending: false,
    phoneFrameCount: 0,
    phoneFrameStartTime: 0,
};

// ═══════════════════════════════════════════════════════════════
// Tab Switching
// ═══════════════════════════════════════════════════════════════

function switchTab(tabName) {
    // Update tab buttons
    document.querySelectorAll('.tab-btn').forEach((btn) => {
        btn.classList.toggle('active', btn.dataset.tab === tabName);
    });

    // Update tab content
    document.querySelectorAll('.tab-content').forEach((content) => {
        content.classList.toggle('active', content.id === `tab-${tabName}`);
    });

    STATE.currentTab = tabName;

    // Stop camera resources when leaving camera tab
    if (tabName !== 'camera') {
        stopCameraPolling();
        // Pause phone camera frame capture (keep stream alive)
        if (STATE.phoneCameraInterval) {
            clearInterval(STATE.phoneCameraInterval);
            STATE.phoneCameraInterval = null;
        }
    } else {
        if (STATE.cameraActive) {
            startCameraPolling();
        }
        // Resume phone camera frame capture
        if (STATE.phoneCameraActive && !STATE.phoneCameraInterval) {
            STATE.phoneFramePending = false;
            STATE.phoneCameraInterval = setInterval(sendPhoneFrame, 250);
        }
    }
}

// ═══════════════════════════════════════════════════════════════
// Camera Tab
// ═══════════════════════════════════════════════════════════════

function startCamera() {
    // Stop phone camera if active
    if (STATE.phoneCameraActive) {
        stopPhoneCamera();
    }

    const btnStart = document.getElementById('btnCameraStart');
    const btnStop = document.getElementById('btnCameraStop');
    const btnSnapshot = document.getElementById('btnSnapshot');
    const feed = document.getElementById('cameraFeed');
    const placeholder = document.getElementById('cameraPlaceholder');

    btnStart.disabled = true;
    btnStart.textContent = '⏳ Starting...';

    fetch('/camera/start', { method: 'POST' })
        .then((res) => res.json())
        .then((data) => {
            if (data.status === 'ok') {
                STATE.cameraActive = true;
                feed.src = '/video_feed';
                placeholder.style.display = 'none';
                feed.style.display = 'block';
                btnStart.textContent = '▶ Camera Active';
                btnStart.disabled = true;
                btnStop.disabled = false;
                btnSnapshot.disabled = false;
                addLogEntry('cameraEventLog', 'Camera started successfully', 'success');
                startCameraPolling();
                updateGlobalStatus('active');
            } else {
                throw new Error(data.message);
            }
        })
        .catch((err) => {
            btnStart.disabled = false;
            btnStart.textContent = '▶ Start Camera';
            addLogEntry('cameraEventLog', `Failed: ${err.message}`, 'error');
        });
}

function stopCamera() {
    // If phone camera is active, stop it instead
    if (STATE.phoneCameraActive) {
        stopPhoneCamera();
        return;
    }

    const btnStart = document.getElementById('btnCameraStart');
    const btnStop = document.getElementById('btnCameraStop');
    const btnSnapshot = document.getElementById('btnSnapshot');
    const feed = document.getElementById('cameraFeed');
    const placeholder = document.getElementById('cameraPlaceholder');

    btnStop.disabled = true;
    btnSnapshot.disabled = true;
    stopCameraPolling();

    fetch('/camera/stop', { method: 'POST' })
        .then((res) => res.json())
        .then(() => {
            STATE.cameraActive = false;
            feed.src = '';
            feed.style.display = 'none';
            placeholder.style.display = 'flex';
            btnStart.disabled = false;
            btnStart.textContent = '🖥️ Server Cam';
            document.getElementById('fpsDisplay').textContent = 'FPS: --';
            addLogEntry('cameraEventLog', 'Server camera stopped', 'info');
            updateGlobalStatus('idle');
        })
        .catch((err) => {
            btnStop.disabled = false;
            addLogEntry('cameraEventLog', `Error stopping camera: ${err.message}`, 'error');
        });
}

function startCameraPolling() {
    stopCameraPolling();
    STATE.cameraPollInterval = setInterval(pollCameraStatus, 1000);
}

function stopCameraPolling() {
    if (STATE.cameraPollInterval) {
        clearInterval(STATE.cameraPollInterval);
        STATE.cameraPollInterval = null;
    }
}

function pollCameraStatus() {
    if (!STATE.cameraActive) return;

    fetch('/camera/status')
        .then((res) => res.json())
        .then((data) => {
            if (data.active) {
                document.getElementById('fpsDisplay').textContent = `FPS: ${data.fps}`;
            }
        })
        .catch(() => {});
}

// ═══════════════════════════════════════════════════════════════
// Phone Camera (getUserMedia)
// ═══════════════════════════════════════════════════════════════

function startPhoneCamera() {
    // Stop server camera if active
    if (STATE.cameraActive) {
        stopCamera();
    }

    const btnPhone = document.getElementById('btnPhoneCam');
    const btnStop = document.getElementById('btnCameraStop');
    const btnSnapshot = document.getElementById('btnSnapshot');
    const btnServer = document.getElementById('btnCameraStart');
    const feed = document.getElementById('cameraFeed');
    const placeholder = document.getElementById('cameraPlaceholder');
    const wrapper = document.getElementById('phoneCamWrapper');
    const video = document.getElementById('phoneVideo');

    btnPhone.disabled = true;
    btnPhone.textContent = '⏳ Starting...';

    // Check for getUserMedia support
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        addLogEntry('cameraEventLog', 'Phone camera not supported on this device/browser', 'error');
        btnPhone.disabled = false;
        btnPhone.textContent = '📱 Phone Cam';
        return;
    }

    // Prefer the rear/environment camera on phones
    navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } }
    })
        .then((stream) => {
            STATE.phoneCameraActive = true;
            STATE.phoneCameraStream = stream;
            STATE.phoneFrameCount = 0;
            STATE.phoneFrameStartTime = performance.now();
            STATE.phoneFramePending = false;

            // Attach stream to video element
            video.srcObject = stream;
            video.play();

            // Show phone cam wrapper, hide others
            wrapper.style.display = 'flex';
            feed.style.display = 'none';
            placeholder.style.display = 'none';

            // Update button states
            btnPhone.disabled = true;
            btnPhone.textContent = '📱 Phone Cam Active';
            btnStop.disabled = false;
            btnSnapshot.disabled = false;
            btnServer.disabled = true;

            addLogEntry('cameraEventLog', 'Phone camera started', 'success');
            updateGlobalStatus('active');

            // Start capture loop (~4 FPS)
            STATE.phoneCameraInterval = setInterval(sendPhoneFrame, 250);
        })
        .catch((err) => {
            addLogEntry('cameraEventLog', `Phone camera error: ${err.message}`, 'error');
            btnPhone.disabled = false;
            btnPhone.textContent = '📱 Phone Cam';
        });
}

function stopPhoneCamera() {
    const btnStart = document.getElementById('btnCameraStart');
    const btnStop = document.getElementById('btnCameraStop');
    const btnPhone = document.getElementById('btnPhoneCam');
    const btnSnapshot = document.getElementById('btnSnapshot');
    const feed = document.getElementById('cameraFeed');
    const placeholder = document.getElementById('cameraPlaceholder');
    const wrapper = document.getElementById('phoneCamWrapper');
    const video = document.getElementById('phoneVideo');

    btnStop.disabled = true;
    btnSnapshot.disabled = true;

    // Stop capture loop
    if (STATE.phoneCameraInterval) {
        clearInterval(STATE.phoneCameraInterval);
        STATE.phoneCameraInterval = null;
    }

    // Release media stream tracks
    if (STATE.phoneCameraStream) {
        STATE.phoneCameraStream.getTracks().forEach(function (track) { track.stop(); });
        STATE.phoneCameraStream = null;
    }

    // Clear video source
    video.srcObject = null;

    STATE.phoneCameraActive = false;
    STATE.phoneFramePending = false;
    STATE.phoneFrameCount = 0;

    // Hide wrapper, show placeholder
    wrapper.style.display = 'none';
    feed.style.display = 'none';
    placeholder.style.display = 'flex';

    // Re-enable buttons
    btnPhone.disabled = false;
    btnPhone.textContent = '📱 Phone Cam';
    btnStart.disabled = false;
    btnStart.textContent = '🖥️ Server Cam';

    document.getElementById('fpsDisplay').textContent = 'FPS: --';
    addLogEntry('cameraEventLog', 'Phone camera stopped', 'info');
    updateGlobalStatus('idle');
}

function sendPhoneFrame() {
    if (!STATE.phoneCameraActive || STATE.phoneFramePending) return;

    const video = document.getElementById('phoneVideo');
    const canvas = document.getElementById('phoneCanvas');

    // Wait for video to have actual frames
    if (!video.videoWidth || !video.videoHeight) return;

    STATE.phoneFramePending = true;

    // Create a temporary canvas to capture the current video frame
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = video.videoWidth;
    tempCanvas.height = video.videoHeight;
    const tempCtx = tempCanvas.getContext('2d');
    tempCtx.drawImage(video, 0, 0);

    // Match the overlay canvas drawing buffer size to the video frame
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    // Convert the captured frame to a JPEG blob
    tempCanvas.toBlob(function (blob) {
        if (!blob) {
            STATE.phoneFramePending = false;
            return;
        }

        const formData = new FormData();
        formData.append('frame', blob, 'frame.jpg');

        fetch('/detect/frame', { method: 'POST', body: formData })
            .then(function (res) { return res.json(); })
            .then(function (data) {
                STATE.phoneFramePending = false;

                if (data.status === 'ok') {
                    STATE.phoneFrameCount++;

                    // Draw bounding boxes and targets on the overlay canvas
                    drawPhoneAnnotations(data.regions || [], canvas, video);

                    // Update FPS display
                    const elapsed = (performance.now() - STATE.phoneFrameStartTime) / 1000;
                    if (elapsed > 0) {
                        const fps = STATE.phoneFrameCount / elapsed;
                        document.getElementById('fpsDisplay').textContent = 'FPS: ' + fps.toFixed(1);
                    }

                    // Update global status
                    if (data.fire_detected) {
                        updateGlobalStatus('fire');
                    } else {
                        updateGlobalStatus('active');
                    }
                }
            })
            .catch(function () {
                STATE.phoneFramePending = false;
            });
    }, 'image/jpeg', 0.80);
}

function drawPhoneAnnotations(regions, canvas, video) {
    var ctx = canvas.getContext('2d');

    // Clear previous frame annotations
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!regions || regions.length === 0) return;

    // NOTE: Both the <video> and <canvas> are CSS-mirrored (scaleX(-1)),
    // so drawing at server-returned coordinates naturally aligns with the
    // mirrored video. No coordinate mirroring needed.

    for (var i = 0; i < regions.length; i++) {
        var r = regions[i];
        var x = r.x;
        var y = r.y;
        var w = r.w;
        var h = r.h;
        var cx = r.centroid_x;
        var cy = r.centroid_y;

        // ── Bounding box ──
        ctx.strokeStyle = '#f97316';
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);

        // ── Confidence label ──
        var conf = Math.round(r.confidence * 100);
        ctx.fillStyle = '#f97316';
        ctx.font = 'bold 12px monospace';
        ctx.fillText(conf + '%', x + 4, y - 6);

        // ── Centroid crosshair (outer ring) ──
        ctx.strokeStyle = 'rgba(255, 200, 0, 0.8)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(cx, cy, 20, 0, Math.PI * 2);
        ctx.stroke();

        // ── Centroid dot ──
        ctx.beginPath();
        ctx.arc(cx, cy, 8, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(255, 200, 0, 0.6)';
        ctx.fill();

        // ── Center bright dot ──
        ctx.beginPath();
        ctx.arc(cx, cy, 3, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();

        // ── Crosshair lines ──
        ctx.beginPath();
        ctx.moveTo(cx - 25, cy); ctx.lineTo(cx - 12, cy);
        ctx.moveTo(cx + 12, cy); ctx.lineTo(cx + 25, cy);
        ctx.moveTo(cx, cy - 25); ctx.lineTo(cx, cy - 12);
        ctx.moveTo(cx, cy + 12); ctx.lineTo(cx, cy + 25);
        ctx.stroke();

        // ── Satellite dots (uniform circle) ──
        for (var angle = 0; angle < 360; angle += 45) {
            var rad = angle * Math.PI / 180;
            var sx = cx + 22 * Math.cos(rad);
            var sy = cy + 22 * Math.sin(rad);
            ctx.beginPath();
            ctx.arc(sx, sy, 4, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(255, 180, 0, 0.8)';
            ctx.fill();
        }
    }
}

// ═══════════════════════════════════════════════════════════════
// Photo Upload Tab
// ═══════════════════════════════════════════════════════════════

function handlePhotoDrop(event) {
    event.preventDefault();
    event.currentTarget.classList.remove('dragover');
    const file = event.dataTransfer.files[0];
    if (file) uploadPhoto(file);
}

function handleDragOver(event) {
    event.preventDefault();
    event.currentTarget.classList.add('dragover');
}

function handleDragLeave(event) {
    event.preventDefault();
    event.currentTarget.classList.remove('dragover');
}

function uploadPhoto(file) {
    if (!file) return;

    if (!file.name.match(/\.(png|jpg|jpeg|bmp|tiff)$/i)) {
        addLogEntry('photoEventLog', `Invalid file type: ${file.name}`, 'error');
        return;
    }

    const zone = document.getElementById('photoUploadZone');
    zone.style.display = 'none';

    // Show original image preview
    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById('originalPhoto').src = e.target.result;
    };
    reader.readAsDataURL(file);

    addLogEntry('photoEventLog', 'Uploading image for analysis...', 'info');

    const formData = new FormData();
    formData.append('image', file);

    fetch('/upload/photo', { method: 'POST', body: formData })
        .then((res) => res.json())
        .then((data) => {
            if (data.status === 'ok') {
                document.getElementById('processedPhoto').src = data.image_url;

                const resultsDiv = document.getElementById('photoResults');
                resultsDiv.style.display = 'block';

                const info = document.getElementById('photoResultInfo');
                if (data.fire_count > 0) {
                    info.innerHTML = `
                        <strong style="color: var(--accent-orange);">🔥 ${data.fire_count} fire region(s) detected!</strong><br/>
                        ${data.regions.map((r) =>
                            `Region at (${r.x}, ${r.y}) \u2014 ${(r.confidence * 100).toFixed(0)}% confidence`
                        ).join('<br/>')}
                    `;
                    addLogEntry('photoEventLog', `Fire detected! ${data.fire_count} region(s)`, 'fire');
                    updateGlobalStatus('fire');
                } else {
                    info.innerHTML = '<strong style="color: var(--accent-green);">\u2705 No fire detected</strong>';
                    addLogEntry('photoEventLog', 'No fire detected', 'success');
                    updateGlobalStatus('safe');
                }
            } else {
                throw new Error(data.message);
            }
        })
        .catch((err) => {
            addLogEntry('photoEventLog', `Error: ${err.message}`, 'error');
            zone.style.display = 'block';
        });
}

function resetPhotoTab() {
    document.getElementById('photoResults').style.display = 'none';
    document.getElementById('photoUploadZone').style.display = 'block';
    document.getElementById('originalPhoto').src = '';
    document.getElementById('processedPhoto').src = '';
    document.getElementById('photoInput').value = '';
    updateGlobalStatus('idle');
}

// ═══════════════════════════════════════════════════════════════
// Video Upload Tab
// ═══════════════════════════════════════════════════════════════

function handleVideoDrop(event) {
    event.preventDefault();
    event.currentTarget.classList.remove('dragover');
    const file = event.dataTransfer.files[0];
    if (file) uploadVideo(file);
}

function uploadVideo(file) {
    if (!file) return;

    if (!file.name.match(/\.(mp4|avi|mov|mkv|webm)$/i)) {
        addLogEntry('videoEventLog', `Invalid file type: ${file.name}`, 'error');
        return;
    }

    const zone = document.getElementById('videoUploadZone');
    zone.style.display = 'none';

    const progressDiv = document.getElementById('videoProgress');
    progressDiv.style.display = 'block';
    document.getElementById('videoStatusText').textContent = 'Uploading video...';
    document.getElementById('videoProgressFill').style.width = '10%';

    addLogEntry('videoEventLog', 'Uploading video for processing...', 'info');

    const formData = new FormData();
    formData.append('video', file);

    fetch('/upload/video', { method: 'POST', body: formData })
        .then((res) => res.json())
        .then((data) => {
            if (data.status === 'ok') {
                addLogEntry('videoEventLog', 'Video uploaded, processing started', 'success');
                document.getElementById('videoStatusText').textContent = 'Processing video...';
                document.getElementById('videoProgressFill').style.width = '30%';
                startVideoPolling(data.file_id);
            } else {
                throw new Error(data.message);
            }
        })
        .catch((err) => {
            addLogEntry('videoEventLog', `Upload error: ${err.message}`, 'error');
            progressDiv.style.display = 'none';
            zone.style.display = 'block';
        });
}

function startVideoPolling(fileId) {
    STATE.videoFileId = fileId;
    if (STATE.videoPollInterval) {
        clearInterval(STATE.videoPollInterval);
    }

    const statusText = document.getElementById('videoStatusText');
    const progressFill = document.getElementById('videoProgressFill');
    const frameCount = document.getElementById('videoFrameCount');

    STATE.videoPollInterval = setInterval(() => {
        fetch(`/video/status/${fileId}`)
            .then((res) => res.json())
            .then((data) => {
                const progressDiv = document.getElementById('videoProgress');

                if (data.status === 'ready') {
                    clearInterval(STATE.videoPollInterval);
                    STATE.videoPollInterval = null;

                    addLogEntry('videoEventLog', `Processing complete! ${data.frames_processed} frames`, 'success');
                    statusText.textContent = 'Processing complete!';
                    progressFill.style.width = '100%';

                    setTimeout(() => {
                        progressDiv.style.display = 'none';
                        const resultsDiv = document.getElementById('videoResults');
                        resultsDiv.style.display = 'block';
                        document.getElementById('processedVideo').src = `/processed_video_feed/${fileId}`;
                        document.getElementById('videoResultInfo').innerHTML =
                            `<strong>\u2705 Processing complete</strong> \u2014 ${data.frames_processed} output frames`;
                        updateGlobalStatus('safe');
                    }, 500);

                } else if (data.status === 'error') {
                    clearInterval(STATE.videoPollInterval);
                    STATE.videoPollInterval = null;
                    addLogEntry('videoEventLog', 'Video processing failed', 'error');
                    statusText.textContent = 'Processing failed!';
                    progressFill.style.width = '0%';
                    progressFill.style.background = 'var(--accent-red)';

                } else if (data.status === 'processing') {
                    // Show frame count with total if available
                    const total = data.total_frames || '?';
                    const frames = data.frames_processed;
                    frameCount.textContent = `${frames} / ${total} frames`;

                    // Progress: 30% → 90% as frames increase
                    // If we know the total, use it for accurate progress
                    if (data.total_frames && data.total_frames > 0) {
                        const pct = 30 + (frames / data.total_frames) * 60;
                        progressFill.style.width = `${Math.min(90, pct)}%`;
                    } else {
                        // Unknown total: incremental approach
                        const pct = Math.min(90, 30 + frames * 0.5);
                        progressFill.style.width = `${pct}%`;
                    }
                    statusText.textContent = `Processing video... (step ${data.frame_step || 1})`;
                }
            })
            .catch(() => {});
    }, 500);
}

function resetVideoTab() {
    if (STATE.videoPollInterval) {
        clearInterval(STATE.videoPollInterval);
        STATE.videoPollInterval = null;
    }

    document.getElementById('videoResults').style.display = 'none';
    document.getElementById('videoProgress').style.display = 'none';
    document.getElementById('videoUploadZone').style.display = 'block';
    document.getElementById('processedVideo').src = '';
    document.getElementById('videoInput').value = '';
    document.getElementById('videoProgressFill').style.width = '0%';
    document.getElementById('videoProgressFill').style.background = '';
    updateGlobalStatus('idle');
}

// ═══════════════════════════════════════════════════════════════
// Snapshot Capture
// ═══════════════════════════════════════════════════════════════

function captureSnapshot() {
    const btnSnapshot = document.getElementById('btnSnapshot');
    btnSnapshot.disabled = true;
    btnSnapshot.textContent = '⏳ Saving...';

    fetch('/camera/snapshot', { method: 'POST' })
        .then((res) => res.json())
        .then((data) => {
            if (data.status === 'ok') {
                addLogEntry('cameraEventLog', `Snapshot saved`, 'success');
                // Open the snapshot in a new tab
                window.open(data.image_url, '_blank');
            } else {
                throw new Error(data.message);
            }
        })
        .catch((err) => {
            addLogEntry('cameraEventLog', `Snapshot failed: ${err.message}`, 'error');
        })
        .finally(() => {
            btnSnapshot.disabled = false;
            btnSnapshot.textContent = '📸 Capture';
        });
}

// ═══════════════════════════════════════════════════════════════
// Sensitivity
// ═══════════════════════════════════════════════════════════════

function updateSensitivity(value) {
    const mode = document.getElementById('modeIndicator').textContent.trim();
    const valDisplay = document.getElementById('sensitivityValue');

    fetch('/settings/sensitivity', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sensitivity: parseFloat(value) }),
    })
        .then((res) => res.json())
        .then((data) => {
            if (data.status === 'ok') {
                if (mode === 'ML' && data.ml_threshold !== undefined) {
                    valDisplay.textContent = `${value} (thr:${(data.ml_threshold * 100).toFixed(0)}%)`;
                } else {
                    valDisplay.textContent = value;
                }
                addLogEntry('cameraEventLog', `Sensitivity set to ${value}`, 'info');
            }
        })
        .catch(() => {});
}

// ═══════════════════════════════════════════════════════════════
// Detection Mode Toggle
// ═══════════════════════════════════════════════════════════════

function toggleDetectionMode() {
    const indicator = document.getElementById('modeIndicator');
    const currentMode = indicator.textContent.trim().toLowerCase();
    const newMode = currentMode === 'hsv' ? 'ml' : 'hsv';

    fetch('/settings/detection_mode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: newMode }),
    })
        .then((res) => res.json())
        .then((data) => {
            if (data.status === 'ok') {
                indicator.textContent = data.mode.toUpperCase();
                indicator.className = `mode-indicator mode-${data.mode}`;
                addLogEntry('cameraEventLog', `Switched to ${data.mode.toUpperCase()} detection mode`, 'info');
            }
        })
        .catch((err) => {
            addLogEntry('cameraEventLog', `Failed to switch mode: ${err.message}`, 'error');
        });
}

// Load current detection mode on startup
function loadDetectionMode() {
    fetch('/settings/detection_mode')
        .then((res) => res.json())
        .then((data) => {
            const indicator = document.getElementById('modeIndicator');
            if (indicator) {
                indicator.textContent = data.mode.toUpperCase();
                indicator.className = `mode-indicator mode-${data.mode}`;
            }
        })
        .catch(() => {});
}

// ═══════════════════════════════════════════════════════════════
// Event Log
// ═══════════════════════════════════════════════════════════════

function addLogEntry(logId, message, type = 'info') {
    const logBody = document.querySelector(`#${logId} .log-body`);
    if (!logBody) return;

    const now = new Date();
    const time = now.toLocaleTimeString('en-US', { hour12: false });

    const entry = document.createElement('div');
    entry.className = `log-entry ${type}`;
    entry.innerHTML = `<span class="timestamp">[${time}]</span> ${message}`;

    logBody.appendChild(entry);
    logBody.scrollTop = logBody.scrollHeight;

    while (logBody.children.length > 50) {
        logBody.removeChild(logBody.firstChild);
    }
}

function clearLog(logId) {
    const logBody = document.querySelector(`#${logId} .log-body`);
    if (logBody) {
        logBody.innerHTML = '<div class="log-entry info">Log cleared.</div>';
    }
}

// ═══════════════════════════════════════════════════════════════
// Global Status
// ═══════════════════════════════════════════════════════════════

function updateGlobalStatus(status) {
    const dot = document.getElementById('statusDot');
    const text = document.getElementById('statusText');

    switch (status) {
        case 'fire':
            dot.className = 'status-dot fire';
            text.textContent = 'FIRE DETECTED';
            break;
        case 'safe':
            dot.className = 'status-dot';
            text.textContent = 'No Fire';
            break;
        case 'active':
            dot.className = 'status-dot';
            text.textContent = 'Monitoring';
            break;
        case 'idle':
            dot.className = 'status-dot inactive';
            text.textContent = 'Ready';
            break;
        default:
            dot.className = 'status-dot';
            text.textContent = 'Monitoring';
    }
}

// ═══════════════════════════════════════════════════════════════
// Initialization
// ═══════════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {
    updateGlobalStatus('idle');
    loadDetectionMode();
    addLogEntry('cameraEventLog', 'FireSentinel initialized. Ready.', 'info');
    addLogEntry('photoEventLog', 'FireSentinel initialized. Ready.', 'info');
    addLogEntry('videoEventLog', 'FireSentinel initialized. Ready.', 'info');

    console.log('FireSentinel initialized');
});
