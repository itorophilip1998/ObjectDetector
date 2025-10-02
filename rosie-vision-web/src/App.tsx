import { useState, useRef, useEffect } from "react";
import * as tf from "@tensorflow/tfjs";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
import "./App.css";

interface Detection {
  class: string;
  score: number;
  bbox: [number, number, number, number];
}

function App() {
  const [model, setModel] = useState<cocoSsd.ObjectDetection | null>(null);
  const [loading, setLoading] = useState(true);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [isDetecting, setIsDetecting] = useState(false);
  const [cameraPermission, setCameraPermission] = useState<boolean | null>(
    null
  );
  const [error, setError] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [detectionInterval, setDetectionInterval] = useState<number | null>(
    null
  );
  const [showSidebar, setShowSidebar] = useState(false);
  const [cameraLoading, setCameraLoading] = useState(false);

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Initialize TensorFlow.js and load the COCO-SSD model
  useEffect(() => {
    const initializeModel = async () => {
      try {
        console.log("Starting model initialization...");
        console.log("TensorFlow.js version:", tf.version);

        // Add a timeout to prevent infinite loading
        const timeoutId = setTimeout(() => {
          console.error("Model loading timeout after 30 seconds");
          setError(
            "Model loading is taking too long. Please check your internet connection and refresh."
          );
          setLoading(false);
        }, 30000);

        console.log("Loading COCO-SSD model...");
        const loadedModel = await cocoSsd.load();

        clearTimeout(timeoutId);
        setModel(loadedModel);
        console.log("COCO-SSD model loaded successfully!");
        setLoading(false);
      } catch (error) {
        console.error("Error loading model:", error);
        setError(
          `Failed to load AI model: ${
            error instanceof Error ? error.message : "Unknown error"
          }. Please check your internet connection and refresh the page.`
        );
        setLoading(false);
      }
    };

    initializeModel();
  }, []);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (detectionInterval) {
        clearInterval(detectionInterval);
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, [detectionInterval]);

  // Initialize WebRTC camera stream
  const initializeCamera = async () => {
    try {
      console.log("Initializing WebRTC camera...");
      console.log("Video ref current:", videoRef.current);
      setCameraLoading(true);
      setError(null);

      // WebRTC camera constraints
      const constraints = {
        video: {
          width: { ideal: 1280, max: 1920 },
          height: { ideal: 720, max: 1080 },
          frameRate: { ideal: 30, max: 60 },
          facingMode: "environment", // Use back camera if available
        },
        audio: false,
      };

      // Get WebRTC media stream
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      console.log("WebRTC stream obtained:", stream);
      console.log("Video tracks:", stream.getVideoTracks());

      // Wait for video element to be available
      let attempts = 0;
      while (!videoRef.current && attempts < 50) {
        await new Promise((resolve) => setTimeout(resolve, 100));
        attempts++;
      }

      if (!videoRef.current) {
        console.error("Video element not found after waiting");
        setError("Video element not found. Please refresh the page.");
        setCameraLoading(false);
        return;
      }

      console.log("Video element found, setting up WebRTC stream...");

      // Set up WebRTC video element
      videoRef.current.srcObject = stream;
      streamRef.current = stream;

      // WebRTC video event handlers
      videoRef.current.onloadedmetadata = () => {
        console.log("WebRTC video metadata loaded");
        console.log(
          "Video dimensions:",
          videoRef.current?.videoWidth,
          "x",
          videoRef.current?.videoHeight
        );
        // Show video immediately when metadata loads
        if (videoRef.current) {
          videoRef.current.style.display = "block";
        }
        setCameraPermission(true);
        setCameraLoading(false);
      };

      videoRef.current.oncanplay = () => {
        console.log("WebRTC video can play");
      };

      videoRef.current.onplay = () => {
        console.log("WebRTC video started playing");
      };

      videoRef.current.onerror = (e) => {
        console.error("WebRTC video error:", e);
        setError("Video playback error");
        setCameraLoading(false);
      };

      // Force video to load and play
      videoRef.current.load();

      // Start WebRTC video playback with timeout
      const playPromise = videoRef.current.play();
      if (playPromise !== undefined) {
        playPromise
          .then(() => {
            console.log("WebRTC video play() successful");
          })
          .catch((playError) => {
            console.error("WebRTC video play() failed:", playError);
            // Try again after a short delay
            setTimeout(() => {
              if (videoRef.current) {
                videoRef.current.play().catch(console.error);
              }
            }, 100);
          });
      }

      // Fallback: ensure video shows even if play() fails
      setTimeout(() => {
        if (videoRef.current && videoRef.current.readyState >= 2) {
          console.log("Fallback: Video ready, showing video");
          if (videoRef.current) {
            videoRef.current.style.display = "block";
          }
          setCameraPermission(true);
          setCameraLoading(false);
        }
      }, 1000);
    } catch (error) {
      console.error("WebRTC camera error:", error);
      setError(
        `Camera access failed: ${
          error instanceof Error ? error.message : "Unknown error"
        }. Please check camera permissions.`
      );
      setCameraLoading(false);
    }
  };

  // Draw bounding boxes on the video with better spacing and visibility
  const drawBoundingBoxes = (detections: Detection[]) => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Clear previous drawings
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw bounding boxes with enhanced visibility
    detections.forEach((detection, index) => {
      const [x, y, width, height] = detection.bbox;

      // Enhanced bounding box with gradient
      const gradient = ctx.createLinearGradient(x, y, x + width, y + height);
      gradient.addColorStop(0, "#4A90E2");
      gradient.addColorStop(1, "#357ABD");

      ctx.strokeStyle = gradient;
      ctx.lineWidth = 4;
      ctx.setLineDash([5, 5]);
      ctx.strokeRect(x, y, width, height);
      ctx.setLineDash([]);

      // Draw corner markers for better visibility
      const cornerSize = 20;
      ctx.fillStyle = "#4A90E2";
      ctx.fillRect(x - 2, y - 2, cornerSize, 4);
      ctx.fillRect(x - 2, y - 2, 4, cornerSize);
      ctx.fillRect(x + width - cornerSize + 2, y - 2, cornerSize, 4);
      ctx.fillRect(x + width - 2, y - 2, 4, cornerSize);
      ctx.fillRect(x - 2, y + height - 2, cornerSize, 4);
      ctx.fillRect(x - 2, y + height - cornerSize + 2, 4, cornerSize);
      ctx.fillRect(x + width - cornerSize + 2, y + height - 2, cornerSize, 4);
      ctx.fillRect(x + width - 2, y + height - cornerSize + 2, 4, cornerSize);

      // Enhanced label with better spacing and background
      const label = `${detection.class.toUpperCase()}`;
      const confidence = `${(detection.score * 100).toFixed(1)}%`;
      const fullLabel = `${label} ${confidence}`;

      ctx.font = "bold 16px Arial";
      const textWidth = ctx.measureText(fullLabel).width;
      const textHeight = 25;
      const padding = 12;

      // Draw label background with rounded corners
      const labelX = Math.max(10, x);
      const labelY = Math.max(textHeight + 10, y - 10);

      // Background with shadow
      ctx.fillStyle = "rgba(0, 0, 0, 0.8)";
      ctx.fillRect(
        labelX - padding / 2,
        labelY - textHeight - padding / 2,
        textWidth + padding,
        textHeight + padding
      );

      // Main background
      ctx.fillStyle = "#4A90E2";
      ctx.fillRect(
        labelX - padding / 2,
        labelY - textHeight - padding / 2,
        textWidth + padding,
        textHeight + padding
      );

      // Draw label text with better contrast
      ctx.fillStyle = "white";
      ctx.font = "bold 16px Arial";
      ctx.fillText(fullLabel, labelX, labelY - 5);

      // Draw confidence bar
      const barWidth = 100;
      const barHeight = 6;
      const barX = labelX;
      const barY = labelY + 5;

      ctx.fillStyle = "rgba(255, 255, 255, 0.3)";
      ctx.fillRect(barX, barY, barWidth, barHeight);

      ctx.fillStyle = "#00ff88";
      ctx.fillRect(barX, barY, detection.score * barWidth, barHeight);
    });
  };

  // TensorFlow.js object detection with WebRTC video
  const detectObjects = async () => {
    if (!model || !videoRef.current || !canvasRef.current || isDetecting)
      return;

    setIsDetecting(true);
    try {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const ctx = canvas.getContext("2d");

      if (!ctx) throw new Error("Could not get canvas context");

      // Ensure video is ready
      if (video.readyState < 2) {
        console.log("Video not ready, skipping detection");
        setIsDetecting(false);
        return;
      }

      // Set canvas dimensions to match WebRTC video
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;

      // Draw current WebRTC video frame to canvas
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      // Convert canvas to image data for TensorFlow.js
      const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

      console.log("Running TensorFlow.js detection on WebRTC frame...");

      // Run TensorFlow.js object detection
      const predictions = await model.detect(imageData);

      // Filter and format detections
      const formattedDetections: Detection[] = predictions
        .filter((pred) => pred.score > 0.4) // Higher confidence threshold for real-time
        .map((pred) => ({
          class: pred.class,
          score: pred.score,
          bbox: pred.bbox as [number, number, number, number],
        }))
        .sort((a, b) => b.score - a.score);

      setDetections(formattedDetections);

      // Draw bounding boxes on WebRTC video
      drawBoundingBoxes(formattedDetections);

      console.log(
        `TensorFlow.js detected ${formattedDetections.length} objects:`,
        formattedDetections
      );
    } catch (error) {
      console.error("TensorFlow.js detection error:", error);
      setError("AI detection failed. Please try again.");
    } finally {
      setIsDetecting(false);
    }
  };

  // Start continuous TensorFlow.js detection on WebRTC stream
  const startStreaming = () => {
    if (!model || !videoRef.current || isStreaming) return;

    console.log(
      "Starting continuous TensorFlow.js detection on WebRTC stream..."
    );
    setIsStreaming(true);

    // Optimized detection interval for real-time processing
    const interval = setInterval(() => {
      if (!isDetecting) {
        // Prevent overlapping detections
        detectObjects();
      }
    }, 300); // Detect every 300ms for more live performance

    setDetectionInterval(interval);
  };

  // Stop continuous detection
  const stopStreaming = () => {
    if (detectionInterval) {
      clearInterval(detectionInterval);
      setDetectionInterval(null);
    }
    setIsStreaming(false);
    setDetections([]);

    // Clear canvas
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setCameraPermission(false);
  };

  if (loading) {
    return (
      <div className="app">
        <div className="loading-container">
          <div className="spinner"></div>
          <h2>Loading Rosie Vision AI...</h2>
          <p>Initializing TensorFlow.js and COCO-SSD model</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="app">
        <div className="error-container">
          <h2>⚠️ Error</h2>
          <p>{error}</p>
          <button onClick={() => window.location.reload()}>Refresh Page</button>
        </div>
      </div>
    );
  }

  return (
    <div className="app">
      {/* Video element - always rendered for ref access */}
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        className="main-video"
        style={{
          display: cameraPermission ? "block" : "none",
          width: "100vw",
          height: "100vh",
          objectFit: "cover",
          backgroundColor: "#000",
          position: "fixed",
          top: 0,
          left: 0,
          zIndex: 1,
        }}
        onLoadedMetadata={() => console.log("Video metadata loaded")}
        onCanPlay={() => console.log("Video can play")}
        onPlay={() => console.log("Video playing")}
        onError={(e) => console.error("Video error:", e)}
      />

      {!cameraPermission ? (
        <div className="start-screen">
          <div className="start-container">
            <div className="app-title">
              <h1>🔍 Rosie Vision</h1>
              <p>AI Object Detection</p>
            </div>

            <div className="start-button-container">
              <button
                className="start-button"
                onClick={initializeCamera}
                disabled={cameraLoading}
              >
                {cameraLoading ? (
                  <>
                    <div className="spinner"></div>
                    <span>Starting Camera...</span>
                  </>
                ) : (
                  <>
                    <span className="camera-icon">📹</span>
                    <span>Start Camera</span>
                  </>
                )}
              </button>

              {cameraLoading && (
                <p className="loading-text">Initializing camera...</p>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className="meeting-screen">
          {/* Top Bar */}
          <div className="top-bar">
            <div className="meeting-info">
              <h2>🔍 Rosie Vision</h2>
              <span className="status-indicator">
                {isStreaming ? "🔴 Live Detection" : "⏸️ Detection Paused"}
              </span>
            </div>
            <div className="top-controls">
              <button className="minimize-btn" onClick={() => window.close()}>
                ✕
              </button>
            </div>
          </div>

          {/* Main Video Area */}
          <div className="video-container">
            <div className="video-wrapper">
              <canvas ref={canvasRef} className="overlay-canvas" />

              {/* Video Controls Overlay */}
              <div className="video-overlay">
                <div className="detection-status">
                  {isStreaming ? (
                    <div className="live-indicator">
                      <div className="pulse-dot"></div>
                      <span>TensorFlow.js AI Active</span>
                    </div>
                  ) : (
                    <div className="paused-indicator">
                      <span>WebRTC Live - AI Paused</span>
                    </div>
                  )}
                </div>

                {/* WebRTC Status Indicator */}
                <div className="video-status">
                  <div className="status-dot"></div>
                  <span>🔴 LIVE VIDEO</span>
                </div>

                {/* TensorFlow.js Status */}
                <div className="tensorflow-status">
                  <div className="tf-icon">🧠</div>
                  <span>AI Ready</span>
                </div>

                {/* Live Detection Counter */}
                {isStreaming && (
                  <div className="live-counter">
                    <div className="counter-icon">⚡</div>
                    <span>Live Detection Active</span>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Bottom Controls Bar */}
          <div className="bottom-controls">
            <div className="control-group">
              <button
                className={`control-btn ${isStreaming ? "active" : ""}`}
                onClick={isStreaming ? stopStreaming : startStreaming}
                disabled={isDetecting}
              >
                <span className="btn-icon">{isStreaming ? "⏹️" : "🎥"}</span>
                <span className="btn-text">
                  {isStreaming ? "Stop Detection" : "Start Detection"}
                </span>
              </button>

              <button
                className="control-btn"
                onClick={detectObjects}
                disabled={isDetecting || isStreaming}
              >
                <span className="btn-icon">🔍</span>
                <span className="btn-text">
                  {isDetecting ? "Detecting..." : "Single Detection"}
                </span>
              </button>

              <button
                className={`control-btn ${showSidebar ? "active" : ""}`}
                onClick={() => setShowSidebar(!showSidebar)}
              >
                <span className="btn-icon">📋</span>
                <span className="btn-text">Results</span>
              </button>
            </div>

            <div className="control-group">
              <button className="control-btn danger" onClick={stopCamera}>
                <span className="btn-icon">📹</span>
                <span className="btn-text">End Camera</span>
              </button>
            </div>
          </div>

          {/* Detection Results Sidebar */}
          <div className={`results-sidebar ${showSidebar ? "show" : ""}`}>
            <div className="sidebar-header">
              <h3>Detected Objects</h3>
              <span className="count-badge">{detections.length}</span>
            </div>

            <div className="results-list">
              {detections.length === 0 ? (
                <div className="no-results">
                  <div className="no-results-icon">👁️</div>
                  <p>No objects detected</p>
                  <small>Point camera at objects to detect them</small>
                </div>
              ) : (
                detections.map((detection, index) => (
                  <div key={`detection-${index}`} className="detection-card">
                    <div className="detection-info">
                      <div className="detection-class">
                        {detection.class.charAt(0).toUpperCase() +
                          detection.class.slice(1)}
                      </div>
                      <div className="detection-score">
                        {(detection.score * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="confidence-bar">
                      <div
                        className="confidence-fill"
                        style={{ width: `${detection.score * 100}%` }}
                      ></div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
