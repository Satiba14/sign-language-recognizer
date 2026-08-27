import { useEffect, useRef, useState, useCallback } from 'react'
import { HandLandmarker, FilesetResolver } from '@mediapipe/tasks-vision'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const CROP_SIZE = 128
const CROP_PADDING_RATIO = 0.25 // relative padding around the detected hand, like Python's CROP_PADDING
const PREDICT_INTERVAL_MS = 450 // throttle backend calls
const CONFIDENCE_THRESHOLD = 0.6

// Letters known (from evaluate.py) to be visually close and harder for the
// model to separate. Shown honestly in the UI rather than hidden.
const HARD_LETTERS = new Set(['M', 'N', 'E', 'H'])
const ALL_LETTERS = 'ABCDEFGHIKLMNOPQRSTUVWXY'.split('')

function getSquareBBox(landmarks, frameW, frameH) {
  const xs = landmarks.map((l) => l.x * frameW)
  const ys = landmarks.map((l) => l.y * frameH)
  const padding = CROP_PADDING_RATIO * Math.min(frameW, frameH) * 0.3

  let xMin = Math.max(Math.min(...xs) - padding, 0)
  let xMax = Math.min(Math.max(...xs) + padding, frameW)
  let yMin = Math.max(Math.min(...ys) - padding, 0)
  let yMax = Math.min(Math.max(...ys) + padding, frameH)

  const boxW = xMax - xMin
  const boxH = yMax - yMin
  const side = Math.max(boxW, boxH)
  const cx = (xMin + xMax) / 2
  const cy = (yMin + yMax) / 2

  xMin = Math.max(cx - side / 2, 0)
  yMin = Math.max(cy - side / 2, 0)
  const xMax2 = Math.min(xMin + side, frameW)
  const yMax2 = Math.min(yMin + side, frameH)

  return { x: xMin, y: yMin, width: xMax2 - xMin, height: yMax2 - yMin }
}

export default function App() {
  const videoRef = useRef(null)
  const overlayCanvasRef = useRef(null)
  const cropCanvasRef = useRef(null)
  const landmarkerRef = useRef(null)
  const lastPredictTimeRef = useRef(0)
  const rafRef = useRef(null)

  const [status, setStatus] = useState('loading') // loading | ready | no-camera | model-error
  const [backendOnline, setBackendOnline] = useState(null)
  const [prediction, setPrediction] = useState(null) // { letter, confidence, is_confident }
  const [handVisible, setHandVisible] = useState(false)
  const [debugCropUrl, setDebugCropUrl] = useState(null)

  // Check backend health once on mount
  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((r) => r.json())
      .then(() => setBackendOnline(true))
      .catch(() => setBackendOnline(false))
  }, [])

  // Load MediaPipe HandLandmarker + start webcam
  useEffect(() => {
    let stream
    async function init() {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
        )
        landmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numHands: 1,
        })
      } catch (err) {
        console.error('Failed to load hand model', err)
        setStatus('model-error')
        return
      }

      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
        videoRef.current.srcObject = stream
        await videoRef.current.play()
        setStatus('ready')
      } catch (err) {
        console.error('Camera error', err)
        setStatus('no-camera')
      }
    }
    init()

    return () => {
      if (stream) stream.getTracks().forEach((t) => t.stop())
      if (rafRef.current) cancelAnimationFrame(rafRef.current)
    }
  }, [])

  const sendPrediction = useCallback(async (dataUrl) => {
    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_base64: dataUrl }),
      })
      if (!res.ok) throw new Error('Bad response')
      const data = await res.json()
      setPrediction(data)
      setBackendOnline(true)
    } catch (err) {
      setBackendOnline(false)
    }
  }, [])

  // Main detection loop
  useEffect(() => {
    if (status !== 'ready') return

    function loop() {
      const video = videoRef.current
      const overlay = overlayCanvasRef.current
      const cropCanvas = cropCanvasRef.current
      if (!video || !overlay || !cropCanvas || !landmarkerRef.current) {
        rafRef.current = requestAnimationFrame(loop)
        return
      }

      const w = video.videoWidth
      const h = video.videoHeight
      if (w === 0 || h === 0) {
        rafRef.current = requestAnimationFrame(loop)
        return
      }

      overlay.width = w
      overlay.height = h
      const ctx = overlay.getContext('2d')
      ctx.clearRect(0, 0, w, h)

      const results = landmarkerRef.current.detectForVideo(video, performance.now())

      if (results.landmarks && results.landmarks.length > 0) {
        const landmarks = results.landmarks[0]
        setHandVisible(true)

        // Draw landmarks
        ctx.fillStyle = '#4fd1c5'
        ctx.strokeStyle = 'rgba(79, 209, 197, 0.6)'
        landmarks.forEach((l) => {
          ctx.beginPath()
          ctx.arc(l.x * w, l.y * h, 3, 0, 2 * Math.PI)
          ctx.fill()
        })

        const bbox = getSquareBBox(landmarks, w, h)
        ctx.strokeStyle = '#4fd1c5'
        ctx.lineWidth = 2
        ctx.strokeRect(bbox.x, bbox.y, bbox.width, bbox.height)

        // Corner brackets (viewfinder look)
        drawCornerBrackets(ctx, bbox)

        // Throttled crop + predict
        const now = performance.now()
        if (now - lastPredictTimeRef.current > PREDICT_INTERVAL_MS && bbox.width > 10) {
          lastPredictTimeRef.current = now
          cropCanvas.width = CROP_SIZE
          cropCanvas.height = CROP_SIZE
          const cropCtx = cropCanvas.getContext('2d')
          // Flip horizontally to match Python's cv2.flip(frame, 1), used in both
          // collect_data.py and inference.py before every crop. Without this, the
          // model sees a mirror-flipped hand relative to what it was trained on.
          cropCtx.save()
          cropCtx.scale(-1, 1)
          cropCtx.drawImage(
            video,
            bbox.x, bbox.y, bbox.width, bbox.height,
            -CROP_SIZE, 0, CROP_SIZE, CROP_SIZE
          )
          cropCtx.restore()
          const dataUrl = cropCanvas.toDataURL('image/jpeg', 0.85)
          setDebugCropUrl(dataUrl)
          sendPrediction(dataUrl)
        }
      } else {
        setHandVisible(false)
      }

      rafRef.current = requestAnimationFrame(loop)
    }

    rafRef.current = requestAnimationFrame(loop)
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current)
    }
  }, [status, sendPrediction])

  return (
    <div className="app">
      <header className="header">
        <div className="header-eyebrow">CV · MEDIAPIPE · CNN</div>
        <h1 className="header-title">Sign Language Recognizer</h1>
        <p className="header-sub">
          Live ASL alphabet classification &mdash; a custom CNN trained from scratch on
          self-collected hand data.
        </p>
      </header>

      <main className="main">
        <section className="viewfinder-panel">
          <div className="viewfinder">
            <video ref={videoRef} className="video" playsInline muted />
            <canvas ref={overlayCanvasRef} className="overlay" />
            {status === 'loading' && <div className="viewfinder-status">Loading model…</div>}
            {status === 'no-camera' && (
              <div className="viewfinder-status error">
                Camera access denied or unavailable.
              </div>
            )}
            {status === 'model-error' && (
              <div className="viewfinder-status error">
                Could not load the hand-detection model.
              </div>
            )}
            {status === 'ready' && !handVisible && (
              <div className="viewfinder-status">Show a hand to the camera</div>
            )}
          </div>
          <canvas ref={cropCanvasRef} style={{ display: 'none' }} />
        </section>

        <section className="readout-panel">
          <div className="readout-card">
            <div className="readout-label">Prediction</div>
            <div className={`readout-letter ${prediction?.is_confident === false ? 'unsure' : ''}`}>
              {handVisible && prediction ? prediction.letter : '—'}
            </div>
            <div className="readout-confidence">
              {handVisible && prediction ? (
                <>
                  <div className="confidence-bar-track">
                    <div
                      className="confidence-bar-fill"
                      style={{
                        width: `${Math.round(prediction.confidence * 100)}%`,
                        background: prediction.is_confident ? 'var(--accent)' : 'var(--warn)',
                      }}
                    />
                  </div>
                  <span className="confidence-text">
                    {(prediction.confidence * 100).toFixed(0)}% confidence
                    {!prediction.is_confident && ' · low confidence'}
                  </span>
                </>
              ) : (
                <span className="confidence-text muted">Waiting for a hand…</span>
              )}
            </div>
          </div>

          <div className="debug-card">
            <div className="debug-label">Model input (debug)</div>
            <div className="debug-content">
              {debugCropUrl ? (
                <img src={debugCropUrl} alt="Cropped hand sent to model" className="debug-image" />
              ) : (
                <div className="debug-placeholder">No crop yet</div>
              )}
              <p className="debug-hint">
                This is the exact 128×128 image sent to the model. If a letter reads wrong,
                check here first — a cut-off hand, blur, or odd framing explains a lot more
                than the model being "broken."
              </p>
            </div>
          </div>

          <div className="backend-status">
            <span className={`dot ${backendOnline ? 'online' : backendOnline === false ? 'offline' : ''}`} />
            {backendOnline === null && 'Checking API…'}
            {backendOnline === true && 'API connected'}
            {backendOnline === false && 'API unreachable — is the backend running?'}
          </div>

          <div className="letters-strip">
            <div className="letters-strip-label">Recognized letters (J, Z excluded — motion-based)</div>
            <div className="letters-grid">
              {ALL_LETTERS.map((letter) => (
                <span
                  key={letter}
                  className={`letter-chip ${HARD_LETTERS.has(letter) ? 'hard' : ''} ${prediction?.letter === letter && handVisible ? 'active' : ''}`}
                  title={HARD_LETTERS.has(letter) ? 'Visually similar to other letters — occasionally misread' : undefined}
                >
                  {letter}
                </span>
              ))}
            </div>
          </div>
        </section>
      </main>
    </div>
  )
}

function drawCornerBrackets(ctx, bbox) {
  const len = Math.min(bbox.width, bbox.height) * 0.15
  const { x, y, width: w, height: h } = bbox
  ctx.strokeStyle = '#4fd1c5'
  ctx.lineWidth = 3

  const corners = [
    [[x, y + len], [x, y], [x + len, y]],
    [[x + w - len, y], [x + w, y], [x + w, y + len]],
    [[x, y + h - len], [x, y + h], [x + len, y + h]],
    [[x + w - len, y + h], [x + w, y + h], [x + w, y + h - len]],
  ]

  corners.forEach((points) => {
    ctx.beginPath()
    ctx.moveTo(points[0][0], points[0][1])
    points.slice(1).forEach((p) => ctx.lineTo(p[0], p[1]))
    ctx.stroke()
  })
}