'use client';

import { useEffect, useRef, useState } from 'react';
import { useDetectionStore } from '../stores/detection.store';
import { DetectedObject } from '@argos/shared';

interface VideoOverlayProps {
  className?: string;
}

export function VideoOverlay({ className = '' }: VideoOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const [isVideoLoaded, setIsVideoLoaded] = useState(false);

  const { detections, config, isStreaming, selectedCamera } = useDetectionStore();

  // Draw bounding boxes on canvas
  const drawDetections = () => {
    const canvas = canvasRef.current;
    const img = imgRef.current;

    if (!canvas || !img || !isVideoLoaded) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Set canvas size to match image
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;

    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw bounding boxes
    detections.forEach((detection: DetectedObject) => {
      const [x, y, width, height] = detection.box;

      // Choose color based on detection type
      let color = '#10b981'; // default green
      if (detection.class_name === 'face') {
        color = '#3b82f6'; // blue
      } else if (detection.class_name === 'person') {
        color = '#8b5cf6'; // violet
      } else {
        color = '#f59e0b'; // amber
      }

      // Draw bounding box
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, width, height);

      // Draw label background
      const label = detection.name || detection.class_name;
      const confidence = Math.round(detection.conf * 100);
      const labelText = `${label} (${confidence}%)`;

      ctx.fillStyle = color;
      ctx.fillRect(x, y - 20, ctx.measureText(labelText).width + 8, 20);

      // Draw label text
      ctx.fillStyle = 'white';
      ctx.font = '12px Arial';
      ctx.fillText(labelText, x + 4, y - 6);

      // Draw tracking ID if available
      if (detection.trackId) {
        ctx.fillStyle = color;
        ctx.fillRect(x, y + height, 20, 16);
        ctx.fillStyle = 'white';
        ctx.font = '10px Arial';
        ctx.fillText(`ID: ${detection.trackId}`, x + 2, y + height + 12);
      }
    });
  };

  // Update canvas when detections change
  useEffect(() => {
    drawDetections();
  }, [detections, isVideoLoaded]);

  // Reset video state when camera changes
  useEffect(() => {
    setIsVideoLoaded(false);
  }, [selectedCamera]);

  // Handle image load
  const handleImageLoad = () => {
    setIsVideoLoaded(true);
  };

  // Fallback: se o MJPEG falhar (por ex. 503 quando a câmera ainda não iniciou),
  // tentamos re-carregar após um pequeno intervalo.
  const handleImageError = () => {
    const img = imgRef.current;
    if (!img) return;
    setIsVideoLoaded(false);
    const src = img.src;
    // Pequeno delay para evitar loops muito rápidos
    setTimeout(() => {
      img.src = src.split('?')[0] + `?t=${Date.now()}`;
    }, 1000);
  };

  return (
    <div className={`relative ${className}`}>
      {/* Image element for MJPEG stream - only load when streaming */}
      {isStreaming && (
        <img
          ref={imgRef}
          className="w-full h-auto rounded-lg shadow-lg"
          onLoad={handleImageLoad}
          onError={handleImageError}
          style={{ opacity: isVideoLoaded ? 1 : 0 }}
          src={`${process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000'}/video/mjpeg?camera=${selectedCamera}&t=${Date.now()}`}
          alt="Live camera feed"
        />
      )}

      {/* Loading placeholder */}
      {!isStreaming && (
        <div className="w-full h-96 bg-gray-200 dark:bg-gray-800 rounded-lg flex items-center justify-center">
          <div className="text-center">
            <div className="w-16 h-16 bg-gray-300 dark:bg-gray-600 rounded-full flex items-center justify-center mx-auto mb-4">
              <span className="text-2xl">📹</span>
            </div>
            <p className="text-gray-600 dark:text-gray-400 mb-2">Câmera não iniciada</p>
            <p className="text-sm text-gray-500 dark:text-gray-500">Clique em "Iniciar Detecção" para começar</p>
          </div>
        </div>
      )}

      {/* Loading state when streaming but video not loaded */}
      {isStreaming && !isVideoLoaded && (
        <div className="w-full h-96 bg-gray-200 dark:bg-gray-800 rounded-lg flex items-center justify-center">
          <div className="text-center">
            <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500 mx-auto mb-4"></div>
            <p className="text-gray-600 dark:text-gray-400">Carregando vídeo...</p>
          </div>
        </div>
      )}

      {/* Canvas overlay */}
      <canvas
        ref={canvasRef}
        className="absolute top-0 left-0 w-full h-full pointer-events-none rounded-lg"
        style={{ display: isStreaming && isVideoLoaded ? 'block' : 'none' }}
      />

      {/* Detection count overlay */}
      {detections.length > 0 && (
        <div className="absolute top-4 right-4 bg-black bg-opacity-75 text-white px-3 py-1 rounded-md text-sm">
          {detections.length} objeto(s) detectado(s)
        </div>
      )}
    </div>
  );
}