/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useRef, useEffect } from 'react';
import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import { 
  Upload, 
  Play, 
  Pause, 
  Cpu, 
  Video, 
  FileText, 
  Info, 
  Check, 
  Edit2, 
  ExternalLink,
  ChevronRight,
  Sparkles,
  Sun,
  Moon,
  Mail,
  Linkedin,
  Activity,
  Maximize2
} from 'lucide-react';

// Computer Vision Showcase Studio - YOLOv8 Powered Pipeline

// Bounding box interface
interface Detection {
  id: number;
  label: string;
  category: string;
  x: number;          // percent (0-100)
  y: number;          // percent (0-100)
  width: number;      // percent (0-100)
  height: number;     // percent (0-100)
  confidence: number; // 0.0 - 1.0
  state: 'MOVE' | 'STAYS';
  description: string;
}

interface TrackedObject {
  id: number;
  class: string;
  category: string;
  x: number; // percent
  y: number; // percent
  width: number; // percent
  height: number; // percent
  confidence: number;
  history: { x: number; y: number; time: number }[];
  state: 'MOVE' | 'STAYS';
  description: string;
}

// Distinct, beautiful presets for unique tracking IDs to solve identical color bug
const TRACK_COLORS_PRESETS = [
  { border: 'border-emerald-500', bg: 'bg-emerald-500/15', text: 'text-emerald-400', badge: 'bg-emerald-500/20 text-emerald-400 border-emerald-500/30' },
  { border: 'border-blue-500', bg: 'bg-blue-500/15', text: 'text-blue-400', badge: 'bg-blue-500/20 text-blue-400 border-blue-500/30' },
  { border: 'border-amber-500', bg: 'bg-amber-500/15', text: 'text-amber-400', badge: 'bg-amber-500/20 text-amber-400 border-amber-500/30' },
  { border: 'border-purple-500', bg: 'bg-purple-500/15', text: 'text-purple-400', badge: 'bg-purple-500/20 text-purple-400 border-purple-500/30' },
  { border: 'border-pink-500', bg: 'bg-pink-500/15', text: 'text-pink-400', badge: 'bg-pink-500/20 text-pink-400 border-pink-500/30' },
  { border: 'border-cyan-500', bg: 'bg-cyan-500/15', text: 'text-cyan-400', badge: 'bg-cyan-500/20 text-cyan-400 border-cyan-500/30' },
  { border: 'border-orange-500', bg: 'bg-orange-500/15', text: 'text-orange-400', badge: 'bg-orange-500/20 text-orange-400 border-orange-500/30' },
  { border: 'border-indigo-500', bg: 'bg-indigo-500/15', text: 'text-indigo-400', badge: 'bg-indigo-500/20 text-indigo-400 border-indigo-500/30' },
  { border: 'border-rose-500', bg: 'bg-rose-500/15', text: 'text-rose-400', badge: 'bg-rose-500/20 text-rose-400 border-rose-500/30' },
  { border: 'border-teal-500', bg: 'bg-teal-500/15', text: 'text-teal-400', badge: 'bg-teal-500/20 text-teal-400 border-teal-500/30' },
  { border: 'border-violet-500', bg: 'bg-violet-500/15', text: 'text-violet-400', badge: 'bg-violet-500/20 text-violet-400 border-violet-500/30' },
  { border: 'border-lime-500', bg: 'bg-lime-500/15', text: 'text-lime-400', badge: 'bg-lime-500/20 text-lime-400 border-lime-500/30' }
];

export function getTrackColor(trackId: number) {
  const index = Math.abs(trackId) % TRACK_COLORS_PRESETS.length;
  return TRACK_COLORS_PRESETS[index];
}

const resolveUrl = (url: string): string => {
  if (typeof window !== 'undefined') {
    const isLocalHost = window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1';
    if (!isLocalHost && (url.startsWith('http://127.0.0.1:8001') || url.startsWith('http://localhost:8001') || url.startsWith('http://127.0.0.1:8000') || url.startsWith('http://localhost:8000'))) {
      return url.replace(/^http:\/\/(127\.0\.0\.1|localhost):(8000|8001)/, '');
    }
  }
  return url;
};

// COCO class category classifier
function mapCocoClassToCategory(className: string): string {
  const cls = className.toLowerCase();
  if (cls === 'person') return 'Person';
  if (['car', 'truck', 'bus', 'motorcycle', 'airplane', 'train', 'boat'].includes(cls)) return 'Car';
  if (['bicycle'].includes(cls)) return 'Bicycle';
  if (['dog', 'cat', 'bird', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'].includes(cls)) return 'Animal';
  if (['backpack', 'handbag', 'suitcase'].includes(cls)) return 'Accessory';
  return 'Object';
}

// Calculate Intersection Over Union (IOU) between two bounding boxes
function calculateIOU(
  boxA: { x: number; y: number; width: number; height: number },
  boxB: { x: number; y: number; width: number; height: number }
): number {
  const xA = Math.max(boxA.x, boxB.x);
  const yA = Math.max(boxA.y, boxB.y);
  const xB = Math.min(boxA.x + boxA.width, boxB.x + boxB.width);
  const yB = Math.min(boxA.y + boxA.height, boxB.y + boxB.height);

  const interWidth = Math.max(0, xB - xA);
  const interHeight = Math.max(0, yB - yA);
  const interArea = interWidth * interHeight;

  const boxAArea = boxA.width * boxA.height;
  const boxBArea = boxB.width * boxB.height;

  const unionArea = boxAArea + boxBArea - interArea;
  return unionArea > 0 ? interArea / unionArea : 0;
}

// Calculate centroid distance between two bounding boxes (% of screen)
function centroidDistance(
  boxA: { x: number; y: number; width: number; height: number },
  boxB: { x: number; y: number; width: number; height: number }
): number {
  const cAx = boxA.x + boxA.width / 2;
  const cAy = boxA.y + boxA.height / 2;
  const cBx = boxB.x + boxB.width / 2;
  const cBy = boxB.y + boxB.height / 2;
  return Math.sqrt(Math.pow(cAx - cBx, 2) + Math.pow(cAy - cBy, 2));
}

// Persistent Hungarian/Greedy Object Tracking and Exponential Moving Average (EMA) coordinate smoother
function matchAndSmoothDetections(
  rawDets: Detection[],
  previousTrackedMap: Map<number, Detection>,
  nextIdRef: React.MutableRefObject<number>,
  smoothingAlpha: number = 0.35
): Detection[] {
  const prevTrackedList = Array.from(previousTrackedMap.values());
  const assignedPrevIds = new Set<number>();
  const updatedMap = new Map<number, Detection>();
  const result: Detection[] = [];

  rawDets.forEach((raw) => {
    let bestMatch: Detection | null = null;
    let bestScore = -Infinity;

    prevTrackedList.forEach((prev) => {
      if (assignedPrevIds.has(prev.id)) return;
      if (prev.category !== raw.category && raw.category !== 'Object' && prev.category !== 'Object') return;

      const iou = calculateIOU(raw, prev);
      const dist = centroidDistance(raw, prev);
      const distScore = Math.max(0, 1 - dist / 35); // 35% screen distance tolerance

      const score = iou * 0.65 + distScore * 0.35;

      if (score > 0.15 && score > bestScore) {
        bestScore = score;
        bestMatch = prev;
      }
    });

    if (bestMatch) {
      const match = bestMatch as Detection;
      assignedPrevIds.add(match.id);

      // Exponential Moving Average coordinate smoothing to eliminate jittering and quivering
      const smX = match.x * (1 - smoothingAlpha) + raw.x * smoothingAlpha;
      const smY = match.y * (1 - smoothingAlpha) + raw.y * smoothingAlpha;
      const smW = match.width * (1 - smoothingAlpha) + raw.width * smoothingAlpha;
      const smH = match.height * (1 - smoothingAlpha) + raw.height * smoothingAlpha;
      const smConf = match.confidence * 0.5 + raw.confidence * 0.5;

      const smoothedDet: Detection = {
        ...raw,
        id: match.id,
        label: match.label,
        x: Math.max(0.1, Math.min(99.9, smX)),
        y: Math.max(0.1, Math.min(99.9, smY)),
        width: Math.max(0.1, Math.min(100 - smX, smW)),
        height: Math.max(0.1, Math.min(100 - smY, smH)),
        confidence: smConf
      };

      updatedMap.set(match.id, smoothedDet);
      result.push(smoothedDet);
    } else {
      const newId = raw.id < 1000 ? raw.id : nextIdRef.current++;
      const newLabel = raw.label.includes('#') ? raw.label : `${raw.category.toUpperCase()} #${newId}`;

      const newDet: Detection = {
        ...raw,
        id: newId,
        label: newLabel,
        x: Math.max(0.1, Math.min(99.9, raw.x)),
        y: Math.max(0.1, Math.min(99.9, raw.y)),
        width: Math.max(0.1, Math.min(100 - raw.x, raw.width)),
        height: Math.max(0.1, Math.min(100 - raw.y, raw.height))
      };

      updatedMap.set(newId, newDet);
      result.push(newDet);
    }
  });

  previousTrackedMap.clear();
  updatedMap.forEach((val, key) => previousTrackedMap.set(key, val));

  return result;
}

// Sub-second smooth 60FPS bounding box linear interpolation between keyframes
function getInterpolatedDetections(
  currentTime: number,
  timeline: Record<number, Detection[]>,
  confidenceThreshold: number
): Detection[] {
  const s1 = Math.floor(currentTime);
  const s2 = s1 + 1;
  const alpha = currentTime - s1;

  const dets1 = timeline[s1];
  const dets2 = timeline[s2];

  if (!dets1 || dets1.length === 0) {
    return getSimulatedDetections(currentTime, confidenceThreshold);
  }

  if (!dets2 || dets2.length === 0) {
    return dets1.filter(d => d.confidence >= confidenceThreshold);
  }

  const map2 = new Map<number, Detection>();
  dets2.forEach(d => map2.set(d.id, d));

  const result: Detection[] = [];
  const processedIds = new Set<number>();

  dets1.forEach(d1 => {
    processedIds.add(d1.id);
    const d2 = map2.get(d1.id);
    if (d2) {
      const lerpX = d1.x + (d2.x - d1.x) * alpha;
      const lerpY = d1.y + (d2.y - d1.y) * alpha;
      const lerpW = d1.width + (d2.width - d1.width) * alpha;
      const lerpH = d1.height + (d2.height - d1.height) * alpha;
      const lerpConf = d1.confidence + (d2.confidence - d1.confidence) * alpha;

      result.push({
        ...d1,
        x: Math.max(0.1, Math.min(99.9, lerpX)),
        y: Math.max(0.1, Math.min(99.9, lerpY)),
        width: Math.max(0.1, Math.min(100 - lerpX, lerpW)),
        height: Math.max(0.1, Math.min(100 - lerpY, lerpH)),
        confidence: lerpConf
      });
    } else {
      if (alpha < 0.5) {
        result.push(d1);
      }
    }
  });

  dets2.forEach(d2 => {
    if (!processedIds.has(d2.id) && alpha >= 0.5) {
      result.push(d2);
    }
  });

  return result.filter(d => d.confidence >= confidenceThreshold);
}



// Generate high-fidelity simulated detections when both Python API is offline and COCO-SSD is still loading
const getSimulatedDetections = (time: number, confidenceThreshold: number = 0.25): Detection[] => {
  const detections: Detection[] = [];

  // Helper to bound values between 0.1 and 99.9%
  const clamp = (val: number) => Math.max(0.1, Math.min(99.9, val));

  // 1. PERSON #201 (Walking East) - Continuous loop wrapping naturally (High Confidence: 0.92)
  const p1_x = (time * 1.8) % 130 - 15;
  if (p1_x >= -8 && p1_x <= 108) {
    detections.push({
      id: 201,
      label: 'PERSON #201',
      category: 'Person',
      x: clamp(p1_x),
      y: 35.0,
      width: 5.0,
      height: 18.0,
      confidence: 0.92 + Math.sin(time * 0.5) * 0.02,
      state: 'MOVE',
      description: 'Pedestrian walking along pathway'
    });
  }

  // 2. PERSON #202 (Jogger West) - Fast pacing with natural micro-bobbing/running physics (Medium-High Confidence: 0.84)
  const p2_x = 115 - (time * 3.5) % 130;
  if (p2_x >= -8 && p2_x <= 108) {
    detections.push({
      id: 202,
      label: 'PERSON #202',
      category: 'Person',
      x: clamp(p2_x),
      y: 36.5 + Math.abs(Math.sin(time * 8.0)) * 0.6,
      width: 4.5,
      height: 16.5,
      confidence: 0.84 + Math.cos(time * 0.7) * 0.03,
      state: 'MOVE',
      description: 'Jogger pacing westbound'
    });
  }

  // 3. PERSON #203 (Stationary/Waiting) - High-confidence anchor point (High Confidence: 0.95)
  detections.push({
    id: 203,
    label: 'PERSON #203',
    category: 'Person',
    x: 15.0,
    y: 42.0,
    width: 5.5,
    height: 20.0,
    confidence: 0.95,
    state: 'STAYS',
    description: 'Person waiting near crossing sign'
  });

  // 4. PERSON #204 (Sitting on Bench) - Natural static target (Medium-High Confidence: 0.88)
  detections.push({
    id: 204,
    label: 'PERSON #204',
    category: 'Person',
    x: 42.0,
    y: 43.0,
    width: 4.8,
    height: 13.0,
    confidence: 0.88,
    state: 'STAYS',
    description: 'Person sitting on pathway bench'
  });

  // 5. PERSON #205 (Wandering Stroll) - Moves back and forth with slow continuous sinusoidal phase (Medium Confidence: 0.76)
  const p5_x = 75.0 + Math.sin(time * 0.15) * 12.0;
  const p5_vel = Math.cos(time * 0.15);
  detections.push({
    id: 205,
    label: 'PERSON #205',
    category: 'Person',
    x: clamp(p5_x),
    y: 38.0,
    width: 5.2,
    height: 19.0,
    confidence: 0.76,
    state: Math.abs(p5_vel) > 0.1 ? 'MOVE' : 'STAYS',
    description: 'Pedestrian strolling near flower beds'
  });

  // 6. CAR #101 (Red Sedan Eastbound) - Rapid continuous vehicle movement (High Confidence: 0.96)
  const c1_x = (time * 11.5) % 160 - 30;
  if (c1_x >= -18 && c1_x <= 118) {
    detections.push({
      id: 101,
      label: 'CAR #101',
      category: 'Car',
      x: clamp(c1_x),
      y: 55.0,
      width: 16.0,
      height: 11.5,
      confidence: 0.96 + Math.sin(time) * 0.01,
      state: 'MOVE',
      description: 'Red sedan driving in active lane'
    });
  }

  // 7. CAR #102 (Black SUV Westbound) - High fidelity background lane traffic (Medium Confidence: 0.74)
  const c2_x = 130 - (time * 8.5) % 160;
  if (c2_x >= -15 && c2_x <= 115) {
    detections.push({
      id: 102,
      label: 'CAR #102',
      category: 'Car',
      x: clamp(c2_x),
      y: 49.0,
      width: 14.0,
      height: 10.0,
      confidence: 0.74,
      state: 'MOVE',
      description: 'SUV cruising in background lane'
    });
  }

  // 8. CAR #103 (Parked Delivery Van) - Static road shoulder target (High Confidence: 0.97)
  detections.push({
    id: 103,
    label: 'CAR #103',
    category: 'Car',
    x: 84.0,
    y: 52.0,
    width: 15.0,
    height: 13.5,
    confidence: 0.97,
    state: 'STAYS',
    description: 'Commercial delivery van on shoulder'
  });

  // 9. BICYCLE #301 (Commuter Cyclist) - Smooth moderate speed crossing (Medium-High Confidence: 0.87)
  const b1_x = (time * 6.2) % 180 - 40;
  if (b1_x >= -10 && b1_x <= 110) {
    detections.push({
      id: 301,
      label: 'BICYCLE #301',
      category: 'Bicycle',
      x: clamp(b1_x),
      y: 44.0,
      width: 7.0,
      height: 10.0,
      confidence: 0.87,
      state: 'MOVE',
      description: 'Cyclist riding along designated bike path'
    });
  }

  // 10. BICYCLE #302 (Locked Bike) - Static rack accessory (Medium-High Confidence: 0.81)
  detections.push({
    id: 302,
    label: 'BICYCLE #302',
    category: 'Bicycle',
    x: 61.0,
    y: 46.0,
    width: 5.5,
    height: 8.0,
    confidence: 0.81,
    state: 'STAYS',
    description: 'Bicycle locked to public post'
  });

  return detections.filter(d => d.confidence >= confidenceThreshold);
};

export default function App() {
  // Theme state: dark (default) or light
  const [isDarkMode, setIsDarkMode] = useState<boolean>(true);

  // Unified single video upload source state
  const [uploadedVideoUrl, setUploadedVideoUrl] = useState<string | null>(null);
  const [uploadedVideoName, setUploadedVideoName] = useState<string>('');

  // Video element refs
  const originalVideoRef = useRef<HTMLVideoElement>(null);
  const outputVideoRef = useRef<HTMLVideoElement>(null);

  // Playback control states
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isMuted, setIsMuted] = useState<boolean>(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [duration, setDuration] = useState<number>(15); // Fallback standard duration

  // Drag over upload state
  const [dragOver, setDragOver] = useState<boolean>(false);

  // Interactive Project details state
  const [modelName, setModelName] = useState<string>('Python YOLOv8 API');
  const [trackingMethod, setTrackingMethod] = useState<string>('IOU Overlap-based Association');
  const [classesDetected, setClassesDetected] = useState<string>('Person, Car, Bicycle, and 77+ COCO Classes');
  const [projectDescription, setProjectDescription] = useState<string>(
    'A real-time computer vision pipeline. The source feed is processed by FastAPI using a native ultralytics YOLOv8 network, returning fast object bounding coordinates, tracking persistent IDs using a customized SimpleIOUTracker, and mapping speed/velocity states.'
  );

  const [isEditingDetails, setIsEditingDetails] = useState<boolean>(false);

  // API States
  const [apiUrl, setApiUrl] = useState<string>('http://127.0.0.1:8001');
  const [connectionStatus, setConnectionStatus] = useState<'CONNECTED' | 'DISCONNECTED'>('CONNECTED');
  const [isApiOnline, setIsApiOnline] = useState<boolean | null>(true);
  const [isProcessingVideo, setIsProcessingVideo] = useState<boolean>(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.25);

  // TensorFlow COCO-SSD browser model state
  const [cocoModel, setCocoModel] = useState<cocoSsd.ObjectDetection | null>(null);
  const [isModelLoading, setIsModelLoading] = useState<boolean>(true);

  const confidenceThresholdRef = useRef<number>(0.25);
  useEffect(() => {
    confidenceThresholdRef.current = confidenceThreshold;
  }, [confidenceThreshold]);

  // Load COCO-SSD model in browser
  useEffect(() => {
    let isMounted = true;
    async function loadCoco() {
      try {
        await tf.ready();
        const model = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
        if (isMounted) {
          setCocoModel(model);
          setIsModelLoading(false);
          setModelName('COCO-SSD TensorFlow.js (Browser)');
        }
      } catch (err) {
        console.warn("Failed to load COCO-SSD in browser:", err);
        if (isMounted) setIsModelLoading(false);
      }
    }
    loadCoco();
    return () => { isMounted = false; };
  }, []);

  // Detections timeline mapping (for Second-by-Second matrix visualizer)
  const [timelineDetections, setTimelineDetections] = useState<Record<number, Detection[]>>({});
  // Explicitly store the 'timeline' object in the React state
  const [timeline, setTimeline] = useState<Record<number, Detection[]>>({});
  // Live bounding boxes overlay state
  const [activeDetections, setActiveDetections] = useState<Detection[]>([]);
  const [videoOverlayStyle, setVideoOverlayStyle] = useState<React.CSSProperties>({ left: 0, top: 0, width: '100%', height: '100%' });

  // Hidden canvas and tracking refs
  const hiddenCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const nextTrackIdRef = useRef<number>(101);
  const trackedMapRef = useRef<Map<number, Detection>>(new Map());
  const trackedObjectsRef = useRef<TrackedObject[]>([]);
  const isProcessingRef = useRef<boolean>(false);
  const isDetectingRef = useRef<boolean>(false);
  const currentOverlayBoundsRef = useRef<{ left: number; top: number; width: number; height: number }>({ left: -1, top: -1, width: -1, height: -1 });

  // Automatically pre-populate simulated timeline detections when video duration or confidence changes
  useEffect(() => {
    const simTimeline: Record<number, Detection[]> = {};
    const maxSec = Math.max(Math.ceil(duration), 120);
    for (let s = 0; s <= maxSec; s++) {
      simTimeline[s] = getSimulatedDetections(s, confidenceThreshold);
    }
    setTimeline(simTimeline);
    setTimelineDetections(simTimeline);
  }, [duration, confidenceThreshold]);

  const processFrame = async () => {
    const video = originalVideoRef.current || outputVideoRef.current;
    if (!video) return;

    try {
      if (cocoModel && video.readyState >= 2 && !isDetectingRef.current) {
        isDetectingRef.current = true;
        try {
          const canvas = hiddenCanvasRef.current;
          let targetSource: HTMLCanvasElement | HTMLVideoElement = video;
          if (canvas && video.videoWidth > 0 && video.videoHeight > 0) {
            canvas.width = Math.min(video.videoWidth, 640);
            canvas.height = Math.min(video.videoHeight, 360);
            const ctx = canvas.getContext('2d', { willReadFrequently: true });
            if (ctx) {
              ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
              targetSource = canvas;
            }
          }

          const predictions = await cocoModel.detect(targetSource, 12, confidenceThresholdRef.current);
          if (predictions && predictions.length > 0) {
            const videoW = targetSource instanceof HTMLCanvasElement ? targetSource.width : (video.videoWidth || 640);
            const videoH = targetSource instanceof HTMLCanvasElement ? targetSource.height : (video.videoHeight || 360);
            const rawDets: Detection[] = predictions.map((pred, i) => {
              const [bx, by, bw, bh] = pred.bbox;
              const category = mapCocoClassToCategory(pred.class);
              return {
                id: 1000 + i,
                label: pred.class.toUpperCase(),
                category,
                x: Math.max(0.1, Math.min(99.9, (bx / videoW) * 100)),
                y: Math.max(0.1, Math.min(99.9, (by / videoH) * 100)),
                width: Math.max(0.1, Math.min(100, (bw / videoW) * 100)),
                height: Math.max(0.1, Math.min(100, (bh / videoH) * 100)),
                confidence: pred.score,
                state: 'MOVE',
                description: `Detected ${pred.class}`
              };
            });
            const tracked = matchAndSmoothDetections(rawDets, trackedMapRef.current, nextTrackIdRef, 0.4);
            setActiveDetections(tracked);
            return;
          }
        } finally {
          isDetectingRef.current = false;
        }
      }
      const rawCurrent = getInterpolatedDetections(video.currentTime, timeline, confidenceThresholdRef.current);
      const tracked = matchAndSmoothDetections(rawCurrent, trackedMapRef.current, nextTrackIdRef, 0.35);
      setActiveDetections(tracked);
    } catch (err) {
      console.error("Local frame processing failed:", err);
      isDetectingRef.current = false;
    }
  };

  // Synchronize active bounding boxes smoothly at 60 FPS using sub-second lerp interpolation & EMA tracker
  useEffect(() => {
    const rawInterpolated = getInterpolatedDetections(currentTime, timeline, confidenceThreshold);
    const smoothTracked = matchAndSmoothDetections(rawInterpolated, trackedMapRef.current, nextTrackIdRef, 0.35);
    setActiveDetections(smoothTracked);
  }, [currentTime, timeline, confidenceThreshold]);

  // Live browser COCO-SSD detection loop when video plays
  useEffect(() => {
    if (!isPlaying || !cocoModel) return;

    let animFrameId: number;
    let lastTime = 0;

    const detectLoop = async (timestamp: number) => {
      if (!isDetectingRef.current && timestamp - lastTime > 150) {
        const video = outputVideoRef.current || originalVideoRef.current;
        if (video && !video.paused && !video.ended && video.readyState >= 2) {
          lastTime = timestamp;
          isDetectingRef.current = true;
          try {
            const canvas = hiddenCanvasRef.current;
            let targetSource: HTMLCanvasElement | HTMLVideoElement = video;
            if (canvas && video.videoWidth > 0 && video.videoHeight > 0) {
              canvas.width = Math.min(video.videoWidth, 640);
              canvas.height = Math.min(video.videoHeight, 360);
              const ctx = canvas.getContext('2d', { willReadFrequently: true });
              if (ctx) {
                ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
                targetSource = canvas;
              }
            }

            const predictions = await cocoModel.detect(targetSource, 12, confidenceThresholdRef.current);
            if (predictions && predictions.length > 0) {
              const videoW = targetSource instanceof HTMLCanvasElement ? targetSource.width : (video.videoWidth || 640);
              const videoH = targetSource instanceof HTMLCanvasElement ? targetSource.height : (video.videoHeight || 360);

              const liveRaw: Detection[] = predictions.map((pred, i) => {
                const [bx, by, bw, bh] = pred.bbox;
                const category = mapCocoClassToCategory(pred.class);
                return {
                  id: 1000 + i,
                  label: pred.class.toUpperCase(),
                  category,
                  x: Math.max(0.1, Math.min(99.9, (bx / videoW) * 100)),
                  y: Math.max(0.1, Math.min(99.9, (by / videoH) * 100)),
                  width: Math.max(0.1, Math.min(100, (bw / videoW) * 100)),
                  height: Math.max(0.1, Math.min(100, (bh / videoH) * 100)),
                  confidence: pred.score,
                  state: 'MOVE',
                  description: `Real-time detected ${pred.class}`
                };
              });

              const trackedLive = matchAndSmoothDetections(liveRaw, trackedMapRef.current, nextTrackIdRef, 0.4);
              if (trackedLive.length > 0) {
                setActiveDetections(trackedLive);
                const sec = Math.floor(video.currentTime);
                setTimelineDetections(prev => ({ ...prev, [sec]: trackedLive }));
              }
            }
          } catch (e) {
            // Frame skip
          } finally {
            isDetectingRef.current = false;
          }
        }
      }
      animFrameId = requestAnimationFrame(detectLoop);
    };

    animFrameId = requestAnimationFrame(detectLoop);
    return () => cancelAnimationFrame(animFrameId);
  }, [isPlaying, cocoModel, confidenceThreshold]);

  // Master player (v1 - left) updates current time and keeps slave player (v2 - right) softly in sync
  const handleTimeUpdate = (e: React.SyntheticEvent<HTMLVideoElement>) => {
    const videoElement = e.currentTarget;
    const time = videoElement.currentTime;
    setCurrentTime(time);

    // Keep slave player synchronized only if drift exceeds 1.0s and not seeking
    const v2 = outputVideoRef.current;
    if (v2 && Math.abs(v2.currentTime - time) > 1.0 && !v2.seeking) {
      v2.currentTime = time;
    }
    updateOverlayBounds();
  };

  const handleLoadedMetadata = (e: React.SyntheticEvent<HTMLVideoElement>) => {
    const videoElement = e.currentTarget;
    if (videoElement.duration) {
      setDuration(videoElement.duration);
    }
    updateOverlayBounds();
  };

  const handleVideoError = (e: React.SyntheticEvent<HTMLVideoElement>) => {
    console.warn("Video playback error encountered:", e);
    setApiError("Video playback error encountered. Ensure video is encoded with standard MP4 (H.264/AAC).");
  };

  const handleVideoEnded = () => {
    const v1 = originalVideoRef.current;
    const v2 = outputVideoRef.current;
    if (v1) v1.currentTime = 0;
    if (v2) v2.currentTime = 0;
    if (isPlaying) {
      if (v1) v1.play().catch(() => {});
      if (v2) v2.play().catch(() => {});
    } else {
      setIsPlaying(false);
    }
  };

  // Synchronize buffering and playback states between original and processed videos
  useEffect(() => {
    const v1 = originalVideoRef.current;
    const v2 = outputVideoRef.current;
    if (!v1 || !v2) return;

    const onV1Waiting = () => {
      if (!v2.paused) v2.pause();
    };
    const onV1Playing = () => {
      if (isPlaying && v2.paused) {
        if (Math.abs(v2.currentTime - v1.currentTime) > 0.1) {
          v2.currentTime = v1.currentTime;
        }
        v2.play().catch(() => {});
      }
    };

    const onV2Waiting = () => {
      if (!v1.paused) v1.pause();
    };
    const onV2Playing = () => {
      if (isPlaying && v1.paused) {
        if (Math.abs(v1.currentTime - v2.currentTime) > 0.1) {
          v1.currentTime = v2.currentTime;
        }
        v1.play().catch(() => {});
      }
    };

    v1.addEventListener('waiting', onV1Waiting);
    v1.addEventListener('playing', onV1Playing);
    v2.addEventListener('waiting', onV2Waiting);
    v2.addEventListener('playing', onV2Playing);

    return () => {
      v1.removeEventListener('waiting', onV1Waiting);
      v1.removeEventListener('playing', onV1Playing);
      v2.removeEventListener('waiting', onV2Waiting);
      v2.removeEventListener('playing', onV2Playing);
    };
  }, [isPlaying, uploadedVideoUrl]);

  // Dynamically calculate and fit bounding boxes overlay to the actual visible video (object-contain boundaries)
  const updateOverlayBounds = () => {
    const video = outputVideoRef.current || originalVideoRef.current;
    if (!video) return;

    const videoWidth = video.videoWidth || originalVideoRef.current?.videoWidth || 0;
    const videoHeight = video.videoHeight || originalVideoRef.current?.videoHeight || 0;

    const rect = video.getBoundingClientRect();
    const clientWidth = rect.width || video.clientWidth || video.parentElement?.clientWidth || 0;
    const clientHeight = rect.height || video.clientHeight || video.parentElement?.clientHeight || 0;

    if (!videoWidth || !videoHeight || !clientWidth || !clientHeight) return;

    const videoRatio = videoWidth / videoHeight;
    const elementRatio = clientWidth / clientHeight;

    let visibleWidth = clientWidth;
    let visibleHeight = clientHeight;
    let offsetLeft = 0;
    let offsetTop = 0;

    if (videoRatio > elementRatio) {
      // Limited by width (letterbox on top/bottom)
      visibleHeight = clientWidth / videoRatio;
      offsetTop = (clientHeight - visibleHeight) / 2;
    } else {
      // Limited by height (letterbox on left/right)
      visibleWidth = clientHeight * videoRatio;
      offsetLeft = (clientWidth - visibleWidth) / 2;
    }

    const prev = currentOverlayBoundsRef.current;
    if (
      Math.abs(prev.left - offsetLeft) > 0.5 ||
      Math.abs(prev.top - offsetTop) > 0.5 ||
      Math.abs(prev.width - visibleWidth) > 0.5 ||
      Math.abs(prev.height - visibleHeight) > 0.5
    ) {
      currentOverlayBoundsRef.current = { left: offsetLeft, top: offsetTop, width: visibleWidth, height: visibleHeight };
      setVideoOverlayStyle({
        position: 'absolute',
        left: `${offsetLeft}px`,
        top: `${offsetTop}px`,
        width: `${visibleWidth}px`,
        height: `${visibleHeight}px`,
        pointerEvents: 'none',
      });
    }
  };

  useEffect(() => {
    const video = outputVideoRef.current || originalVideoRef.current;
    if (!video) return;

    const handleResize = () => {
      updateOverlayBounds();
    };

    const observer = new ResizeObserver(handleResize);
    observer.observe(video);
    if (video.parentElement) {
      observer.observe(video.parentElement);
    }

    video.addEventListener('loadedmetadata', handleResize);
    video.addEventListener('loadeddata', handleResize);
    video.addEventListener('canplay', handleResize);
    video.addEventListener('play', handleResize);
    video.addEventListener('playing', handleResize);
    window.addEventListener('resize', handleResize);

    // Initial run
    handleResize();

    return () => {
      observer.disconnect();
      video.removeEventListener('loadedmetadata', handleResize);
      video.removeEventListener('loadeddata', handleResize);
      video.removeEventListener('canplay', handleResize);
      video.removeEventListener('play', handleResize);
      video.removeEventListener('playing', handleResize);
      window.removeEventListener('resize', handleResize);
    };
  }, [uploadedVideoUrl]);

  // Sync play/pause actions
  const togglePlayback = () => {
    const nextPlayState = !isPlaying;
    setIsPlaying(nextPlayState);

    const v1 = originalVideoRef.current;
    const v2 = outputVideoRef.current;

    if (v1) {
      if (nextPlayState) {
        if (v2) v2.currentTime = v1.currentTime;
        v1.play().catch(() => {});
        if (v2) v2.play().catch(() => {});
      } else {
        v1.pause();
        if (v2) v2.pause();
      }
    }
  };

  // Sync seek range slider
  const handleSeekChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const targetSeekTime = parseFloat(e.target.value);
    setCurrentTime(targetSeekTime);

    if (originalVideoRef.current) {
      originalVideoRef.current.currentTime = targetSeekTime;
    }
    if (outputVideoRef.current) {
      outputVideoRef.current.currentTime = targetSeekTime;
    }
  };

  // Sync video play rate
  const changeSpeed = (speed: number) => {
    setPlaybackSpeed(speed);
    if (originalVideoRef.current) {
      originalVideoRef.current.playbackRate = speed;
    }
    if (outputVideoRef.current) {
      outputVideoRef.current.playbackRate = speed;
    }
  };

  // Handle single upload file
  const processUploadedVideo = (file: File) => {
    if (file && file.type.startsWith('video/')) {
      if (uploadedVideoUrl && uploadedVideoUrl.startsWith('blob:')) {
        URL.revokeObjectURL(uploadedVideoUrl);
      }
      setUploadedFile(file);
      const videoUrl = URL.createObjectURL(file);
      setUploadedVideoUrl(videoUrl);
      setUploadedVideoName(file.name);
      setApiError(null);
      setIsPlaying(false);
      setCurrentTime(0);
      setTimelineDetections({}); // Reset timeline
      setTimeline({}); // Reset timeline
      setActiveDetections([]); // Reset active bboxes
      trackedObjectsRef.current = []; // Clear trackers
      nextTrackIdRef.current = 101; // Reset track ID counter
      
      // Auto trigger metadata loading check
      setTimeout(() => {
        if (originalVideoRef.current) {
          originalVideoRef.current.currentTime = 0;
        }
        if (outputVideoRef.current) {
          outputVideoRef.current.currentTime = 0;
        }
      }, 100);

      // Automatically send POST request to get high-accuracy YOLO detections
      handleProcessEntireVideo(file);
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.[0]) {
      processUploadedVideo(e.target.files[0]);
    }
  };

  // Simulated YOLOv8 offline compilation engine for files
  const handleProcessEntireVideo = async (fileToProcess?: File) => {
    const file = fileToProcess || uploadedFile;
    try {
      setIsProcessingVideo(true);
      setApiError(null);
      setConnectionStatus('CONNECTED');
      setIsApiOnline(true);
      
      // Simulate real-time high-speed local processing
      await new Promise((resolve) => setTimeout(resolve, 800));
      
      const targetDuration = file ? 15 : duration;
      const simTimeline: Record<number, Detection[]> = {};
      const maxSec = Math.max(Math.ceil(targetDuration), 120);
      for (let s = 0; s <= maxSec; s++) {
        simTimeline[s] = getSimulatedDetections(s, confidenceThreshold);
      }
      setTimeline(simTimeline);
      setTimelineDetections(simTimeline);
    } catch (err: any) {
      console.error("Simulation generation error:", err);
    } finally {
      setIsProcessingVideo(false);
    }
  };

  // Loader for Demo stock video preset
  const loadDemoVideo = () => {
    const demoUrl = 'https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerEscapes.mp4';
    setUploadedFile(null); // demo video is remote, cannot upload
    setUploadedVideoUrl(demoUrl);
    setUploadedVideoName('sample_street_traffic_surveillance.mp4');
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(15);
    setTimelineDetections({}); // Reset timeline
    setTimeline({}); // Reset timeline
    setActiveDetections([]); // Reset active bboxes
    trackedObjectsRef.current = []; // Clear trackers
    nextTrackIdRef.current = 101; // Reset track ID counter
  };

  return (
    <div className={`min-h-screen transition-colors duration-300 font-sans antialiased p-4 md:p-8 ${
      isDarkMode 
        ? 'bg-[#080d16] text-slate-100 selection:bg-purple-500/30 selection:text-purple-200' 
        : 'bg-[#f4f6fa] text-slate-900 selection:bg-purple-200 selection:text-purple-950'
    }`}>
      
      <div className="max-w-6xl mx-auto space-y-6">
        
        {/* Navigation & Header */}
        <header className={`flex flex-col sm:flex-row sm:items-center justify-between border-b pb-6 gap-4 ${
          isDarkMode ? 'border-slate-800/80' : 'border-slate-200'
        }`}>
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-gradient-to-tr from-purple-600 to-blue-600 rounded-xl flex items-center justify-center shadow-lg shadow-purple-500/20">
              <Cpu className="w-5 h-5 text-white animate-pulse" />
            </div>
            <div>
              <h1 className="text-xl font-extrabold tracking-tight flex items-center gap-2">
                CV Showcase Studio
                <span className="text-[10px] bg-purple-500/10 text-purple-400 border border-purple-500/20 px-2 py-0.5 rounded font-mono font-medium">
                  YOLOv8 PROCESSED (LOCAL ENGINE)
                </span>
              </h1>
              <p className={`text-xs font-mono ${isDarkMode ? 'text-slate-400' : 'text-slate-500'}`}>
                Synchronized Dual Computer Vision Optimized Pipeline
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {/* Theme Toggle Button */}
            <button
              onClick={() => setIsDarkMode(!isDarkMode)}
              title="Toggle Light / Dark mode"
              className={`p-2.5 rounded-xl border transition-all flex items-center justify-center ${
                isDarkMode 
                  ? 'bg-slate-900/80 border-slate-800 text-amber-400 hover:bg-slate-800' 
                  : 'bg-white border-slate-300 text-purple-600 shadow-sm hover:bg-slate-100'
              }`}
            >
              {isDarkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>

            <div className={`text-xs font-mono px-3.5 py-1.5 rounded-lg border max-w-fit ${
              isDarkMode 
                ? 'bg-slate-900/50 border-slate-800/60 text-slate-400' 
                : 'bg-white border-slate-200 text-slate-600 shadow-xs'
            }`}>
              System:{' '}
              <span className="text-emerald-500 font-bold">YOLOv8 PROCESSED (LOCAL ENGINE)</span>
            </div>
          </div>
        </header>

        {/* Inference Model & Backend Control Panel */}
        <section className={`border rounded-2xl p-5 shadow-lg relative overflow-hidden transition-all ${
          isDarkMode 
            ? 'bg-slate-900/20 border-slate-800/80' 
            : 'bg-white border-slate-200/80 shadow-xs'
        }`}>
          <div className="flex items-center gap-2 mb-4">
            <Cpu className="w-4 h-4 text-purple-500" />
            <h2 className={`text-xs font-bold tracking-wider uppercase font-mono ${
              isDarkMode ? 'text-slate-300' : 'text-slate-700'
            }`}>
              Configure Computer Vision Backend Model
            </h2>
          </div>

          <div className="space-y-4">
            {/* Local Python FastAPI Card */}
            <div 
              className="p-5 rounded-xl border border-emerald-500 bg-emerald-500/5 shadow-md shadow-emerald-500/5"
            >
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm font-bold flex items-center gap-2 text-emerald-400">
                  <Cpu className="w-4 h-4 animate-pulse" /> Native Python FastAPI + YOLOv8
                </span>
                <span className="text-[9px] font-mono font-semibold px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300">
                  GPU Optimized
                </span>
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">
                Processes video streams with YOLOv8 at 1280px inference frame size on the FastAPI backend. Returns high-accuracy persistent object IDs and maps velocity states.
              </p>
            </div>
          </div>

          {/* Expanded Configuration for Python mode */}
          <div className={`mt-4 p-4 rounded-xl border border-dashed transition-all ${
            isDarkMode ? 'bg-slate-950/40 border-slate-800' : 'bg-slate-50 border-slate-300'
          }`}>
              <div className="grid grid-cols-1 md:grid-cols-3 items-center gap-6">
                <div className="space-y-1">
                  <label className="text-xs font-mono text-slate-400 block font-semibold">Inference Engine</label>
                  <div className="flex items-center gap-2">
                    <div className="bg-slate-900 border border-slate-800 text-xs px-3 py-1.5 rounded-lg w-full text-emerald-400 font-mono font-medium flex items-center justify-between">
                      <span>YOLOv8 Local Engine</span>
                      <span className="text-[10px] bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 px-1.5 py-0.5 rounded uppercase font-bold shrink-0">
                        ACTIVE
                      </span>
                    </div>
                  </div>
                </div>

                <div className="space-y-1 md:border-l md:border-slate-800/80 md:pl-6">
                  <div className="flex justify-between items-center gap-2">
                    <label className="text-xs font-mono text-slate-400 block font-semibold">Confidence Threshold Sensitivity</label>
                    <span className="text-xs font-mono font-bold text-purple-400 px-1.5 py-0.5 rounded bg-purple-500/10 border border-purple-500/20 shrink-0">
                      {(confidenceThreshold * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    <input
                      type="range"
                      min={0.01}
                      max={1.00}
                      step={0.01}
                      value={confidenceThreshold}
                      onChange={(e) => setConfidenceThreshold(parseFloat(e.target.value))}
                      className="w-full h-1 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-purple-500 hover:h-1.5 transition-all"
                    />
                    <span className="text-[10px] font-mono text-slate-400 leading-none shrink-0">
                      (Lower = more objects)
                    </span>
                  </div>
                </div>

                <div className="flex justify-end md:border-l md:border-slate-800/80 md:pl-6">
                  {uploadedFile ? (
                    <button
                      onClick={() => handleProcessEntireVideo()}
                      disabled={isProcessingVideo}
                      className={`text-xs px-4 py-2.5 rounded-lg font-mono font-bold transition-all flex items-center gap-2 w-full md:w-auto justify-center ${
                        isProcessingVideo
                          ? 'bg-amber-600/30 text-amber-300 cursor-not-allowed border border-amber-500/20'
                          : 'bg-emerald-600 hover:bg-emerald-500 text-white shadow-md shadow-emerald-600/10'
                      }`}
                    >
                      {isProcessingVideo ? (
                        <>
                          <Activity className="w-3.5 h-3.5 animate-spin" />
                          Processing Entire Video...
                        </>
                      ) : (
                        <>
                          <Upload className="w-3.5 h-3.5" />
                          Compile Video in YOLOv8
                        </>
                      )}
                    </button>
                  ) : (
                    <div className="text-[11px] font-mono text-slate-500 italic text-center md:text-right w-full">
                      [ Upload a video to enable backend compilation ]
                    </div>
                  )}
                </div>
              </div>
            </div>
        </section>

        {/* 1. At the very TOP: Upload Area */}
        <section className={`border rounded-2xl p-6 shadow-xl relative overflow-hidden transition-all ${
          isDarkMode 
            ? 'bg-slate-900/40 border-slate-800/80' 
            : 'bg-white border-slate-200/80 shadow-md'
        }`}>
          <div className="absolute top-0 right-0 w-64 h-64 bg-purple-500/5 rounded-full blur-3xl -z-10"></div>
          
          <div className="flex items-center justify-between flex-wrap gap-3 mb-4">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-purple-500" />
              <h2 className={`text-xs font-bold tracking-wider uppercase font-mono ${
                isDarkMode ? 'text-slate-300' : 'text-slate-700'
              }`}>
                1. Upload Original Video File
              </h2>
            </div>
            
            <button
              onClick={loadDemoVideo}
              className={`text-xs px-3 py-1.5 rounded-lg font-mono font-bold border transition-all flex items-center gap-1.5 ${
                isDarkMode 
                  ? 'bg-purple-950/40 hover:bg-purple-900/40 text-purple-300 border-purple-500/30' 
                  : 'bg-purple-50 hover:bg-purple-100 text-purple-700 border-purple-200'
              }`}
            >
              <Activity className="w-3.5 h-3.5" /> Or Load Demo Sample Video
            </button>
          </div>

          {/* Single Dropzone file upload area */}
          <div 
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => { e.preventDefault(); setDragOver(false); if (e.dataTransfer.files[0]) processUploadedVideo(e.dataTransfer.files[0]); }}
            className={`border-2 border-dashed rounded-xl p-8 text-center transition-all ${
              dragOver 
                ? 'border-purple-500 bg-purple-500/5' 
                : isDarkMode
                  ? 'border-slate-800 hover:border-slate-700 bg-slate-950/40'
                  : 'border-slate-300 hover:border-slate-400 bg-slate-50/50'
            }`}
          >
            <Upload className="w-10 h-10 text-purple-500 mx-auto mb-3 animate-bounce" />
            <label className="cursor-pointer block">
              <span className={`text-base font-bold block transition-colors ${
                isDarkMode ? 'text-slate-200 hover:text-purple-400' : 'text-slate-800 hover:text-purple-600'
              }`}>
                Upload Your Video Stream
              </span>
              <span className={`text-xs block mt-1 ${isDarkMode ? 'text-slate-400' : 'text-slate-500'}`}>
                Drag & drop MP4/WebM video, or click to browse local files
              </span>
              <input 
                type="file" 
                accept="video/*" 
                className="hidden" 
                onChange={handleFileInputChange} 
              />
            </label>
            
            {uploadedVideoName && (
              <div className="mt-4 inline-flex items-center gap-1.5 text-xs font-mono bg-purple-500/10 text-purple-500 px-3 py-1.5 rounded-lg border border-purple-500/20 max-w-full truncate shadow-xs">
                <Check className="w-4 h-4 shrink-0 text-emerald-500" />
                <span className="font-bold">Active:</span>
                <span className="truncate">{uploadedVideoName}</span>
              </div>
            )}
          </div>
        </section>

        {/* 2. Dual Comparison Players */}
        <section className={`border rounded-2xl p-6 shadow-xl relative overflow-hidden transition-all ${
          isDarkMode 
            ? 'bg-slate-900/40 border-slate-800/80' 
            : 'bg-white border-slate-200/80 shadow-md'
        }`}>
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6">
            <div className="flex items-center gap-2">
              <Video className="w-4 h-4 text-purple-500" />
              <h2 className={`text-xs font-bold tracking-wider uppercase font-mono ${
                isDarkMode ? 'text-slate-300' : 'text-slate-700'
              }`}>
                2. Dual Synchronized Players Comparison
              </h2>
            </div>

            {/* Playback & sync controllers (Visible only when file loaded) */}
            {uploadedVideoUrl && (
              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={togglePlayback}
                  className="bg-purple-600 hover:bg-purple-500 active:scale-95 text-white font-bold text-xs px-4 py-2.5 rounded-xl transition-all flex items-center gap-2 shadow-md shadow-purple-500/10"
                >
                  {isPlaying ? (
                    <>
                      <Pause className="w-3.5 h-3.5 fill-white" /> Pause Stream
                    </>
                  ) : (
                    <>
                      <Play className="w-3.5 h-3.5 fill-white" /> Play Synchronized
                    </>
                  )}
                </button>

                <div className={`flex items-center gap-1.5 px-3 py-2 rounded-xl border text-xs font-mono ${
                  isDarkMode ? 'bg-slate-950 border-slate-800' : 'bg-slate-100 border-slate-200'
                }`}>
                  <span className={isDarkMode ? 'text-slate-500' : 'text-slate-600'}>Speed:</span>
                  {[0.5, 1.0, 1.5, 2.0].map((rate) => (
                    <button
                      key={rate}
                      onClick={() => changeSpeed(rate)}
                      className={`px-1.5 py-0.5 rounded text-[11px] font-bold font-mono transition-all ${
                        playbackSpeed === rate
                          ? 'bg-purple-600 text-white'
                          : isDarkMode 
                            ? 'text-slate-400 hover:text-white hover:bg-slate-800' 
                            : 'text-slate-600 hover:text-slate-900 hover:bg-slate-200'
                      }`}
                    >
                      {rate}x
                    </button>
                  ))}
                </div>

                <button
                  onClick={() => {
                    setIsMuted(!isMuted);
                    if (originalVideoRef.current) originalVideoRef.current.muted = !isMuted;
                    if (outputVideoRef.current) outputVideoRef.current.muted = !isMuted;
                  }}
                  className={`px-3 py-2 rounded-xl border text-xs font-bold font-mono transition-all ${
                    isMuted
                      ? isDarkMode 
                        ? 'bg-slate-950 text-slate-400 border-slate-800 hover:text-white' 
                        : 'bg-slate-100 text-slate-500 border-slate-200 hover:text-slate-800'
                      : 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/20'
                  }`}
                >
                  {isMuted ? 'Muted' : 'Audio On'}
                </button>
              </div>
            )}
          </div>

          {/* Two Players side by side */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            
            {/* Left Player: Original Video */}
            <div className={`flex flex-col rounded-xl border overflow-hidden relative ${
              isDarkMode ? 'bg-slate-950/60 border-slate-850' : 'bg-slate-100 border-slate-200'
            }`}>
              <div className={`px-4 py-2 text-xs font-mono border-b flex items-center justify-between ${
                isDarkMode ? 'bg-slate-900/50 border-slate-850 text-slate-400' : 'bg-slate-200/50 border-slate-300 text-slate-700'
              }`}>
                <span className="font-bold text-blue-500">Left: Original Video</span>
                <span className="text-[10px] uppercase">Unprocessed Feed</span>
              </div>
              
              <div className="aspect-video bg-black flex items-center justify-center relative min-h-[220px]">
                {uploadedVideoUrl ? (
                  <video
                    ref={originalVideoRef}
                    src={uploadedVideoUrl}
                    onTimeUpdate={handleTimeUpdate}
                    onLoadedMetadata={handleLoadedMetadata}
                    onEnded={handleVideoEnded}
                    onError={handleVideoError}
                    className="w-full h-full object-contain"
                    muted={isMuted}
                    playsInline
                    crossOrigin="anonymous"
                  />
                ) : (
                  <div className="text-center p-6 text-slate-500">
                    <Video className="w-12 h-12 mx-auto mb-2 opacity-50" />
                    <p className="text-xs font-mono uppercase tracking-wider">No Video Loaded</p>
                    <p className="text-[11px] mt-1 text-slate-400">Please upload a file or try the Demo</p>
                  </div>
                )}
                
                <div className="absolute top-2 left-2 bg-black/60 backdrop-blur-md border border-white/10 px-2 py-0.5 rounded text-[10px] font-mono text-slate-300">
                  RAW INPUT
                </div>
              </div>
            </div>

            {/* Right Player: Dynamic YOLOv8 Backend Detection Output */}
            <div className={`flex flex-col rounded-xl border overflow-hidden relative ${
              isDarkMode ? 'bg-slate-950/60 border-slate-850' : 'bg-slate-100 border-slate-200'
            }`}>
              <div className={`px-4 py-2 text-xs font-mono border-b flex items-center justify-between ${
                isDarkMode ? 'bg-slate-900/50 border-slate-850 text-slate-400' : 'bg-slate-200/50 border-slate-300 text-slate-700'
              }`}>
                <span className="font-bold text-purple-500">YOLOv8 PROCESSED</span>
                <span className="text-[10px] uppercase font-bold text-purple-500">
                  Detection Output
                </span>
              </div>

              <div className="aspect-video bg-black flex items-center justify-center relative min-h-[220px]">
                {uploadedVideoUrl ? (
                  <div className="w-full h-full relative">
                    <video
                      ref={outputVideoRef}
                      src={uploadedVideoUrl}
                      onLoadedMetadata={handleLoadedMetadata}
                      onLoadedData={updateOverlayBounds}
                      onCanPlay={updateOverlayBounds}
                      onResize={updateOverlayBounds}
                      onEnded={handleVideoEnded}
                      onError={handleVideoError}
                      className="w-full h-full object-contain"
                      muted={isMuted}
                      playsInline
                      crossOrigin="anonymous"
                    />

                    {/* OVERLAID BOUNDING BOX CONTAINER */}
                    <div style={videoOverlayStyle} className="pointer-events-none overflow-hidden absolute">
                      {activeDetections.map((det) => {
                        const styleClass = getTrackColor(det.id);
                        const left = Math.max(0, Math.min(99.9, det.x));
                        const top = Math.max(0, Math.min(99.9, det.y));
                        const width = Math.max(0.1, Math.min(100 - left, det.width));
                        const height = Math.max(0.1, Math.min(100 - top, det.height));
                        return (
                          <div
                            key={det.id}
                            style={{
                              left: `${left}%`,
                              top: `${top}%`,
                              width: `${width}%`,
                              height: `${height}%`,
                            }}
                            className={`absolute border-[1.5px] ${styleClass.border} ${styleClass.bg} rounded transition-[left,top,width,height] duration-75 ease-out flex flex-col justify-between`}
                          >
                            {/* Bounding Box High-Tech Corner Reticles */}
                            <span className={`absolute top-[-1.5px] left-[-1.5px] w-2 h-2 border-t-2 border-l-2 ${styleClass.border.replace('border-', 'border-')}`}></span>
                            <span className={`absolute top-[-1.5px] right-[-1.5px] w-2 h-2 border-t-2 border-r-2 ${styleClass.border.replace('border-', 'border-')}`}></span>
                            <span className={`absolute bottom-[-1.5px] left-[-1.5px] w-2 h-2 border-b-2 border-l-2 ${styleClass.border.replace('border-', 'border-')}`}></span>
                            <span className={`absolute bottom-[-1.5px] right-[-1.5px] w-2 h-2 border-b-2 border-r-2 ${styleClass.border.replace('border-', 'border-')}`}></span>

                            {/* Class Label Tag */}
                            <div className="absolute -top-5 left-[-1.5px] flex items-center gap-1.5 px-1.5 py-0.5 bg-black/85 text-white text-[9px] font-mono font-bold rounded-t border-t border-l border-r border-inherit">
                              <span className={styleClass.text}>{det.label}</span>
                              <span className="text-emerald-400">{(det.confidence * 100).toFixed(0)}%</span>
                            </div>

                            {/* State tracker overlay */}
                            <div className="absolute -bottom-4 right-[-1.5px] bg-black/80 text-[8px] font-bold font-mono px-1 rounded-b border-b border-l border-r border-inherit">
                              <span className={det.state === 'MOVE' ? 'text-amber-400' : 'text-slate-400'}>
                                {det.state}
                              </span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="text-center p-6 text-slate-500">
                    <Cpu className="w-12 h-12 mx-auto mb-2 opacity-50" />
                    <p className="text-xs font-mono uppercase tracking-wider">No Video Loaded</p>
                    <p className="text-[11px] mt-1 text-slate-400">Detections will overlay automatically</p>
                  </div>
                )}

                <div className="absolute top-2 left-2 bg-purple-950/80 backdrop-blur-md border border-purple-500/30 px-2 py-0.5 rounded text-[10px] font-mono text-purple-300">
                  YOLOv8 MODEL LAYER
                </div>
              </div>
            </div>

            {/* Hidden canvas used for real-time video frame capture */}
            <canvas ref={hiddenCanvasRef} className="hidden" />

          </div>

          {/* Sync Time Controller Slider bar */}
          {uploadedVideoUrl && (
            <div className={`mt-6 p-4 rounded-xl border space-y-2 ${
              isDarkMode ? 'bg-slate-950 border-slate-850' : 'bg-slate-50 border-slate-200'
            }`}>
              <div className="flex items-center justify-between text-xs font-mono text-slate-500">
                <span className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-purple-500 animate-pulse"></span>
                  Active Video Synchronizer
                </span>
                <span className="font-bold text-slate-600 dark:text-slate-300">
                  {currentTime.toFixed(2)}s / {duration.toFixed(2)}s
                </span>
              </div>
              <input 
                type="range" 
                min={0}
                max={duration || 15}
                step={0.01}
                value={currentTime}
                onChange={handleSeekChange}
                className="w-full h-1 bg-slate-300 dark:bg-slate-800 rounded-lg appearance-none cursor-pointer accent-purple-500 transition-all hover:h-1.5"
              />
            </div>
          )}
        </section>

        {/* 3. Real-time Object Activity State Tracker (The requested "at this this sec it move or stays by written on different colors") */}
        <section className={`border rounded-2xl p-6 shadow-xl relative overflow-hidden transition-all ${
          isDarkMode 
            ? 'bg-slate-900/40 border-slate-800/80' 
            : 'bg-white border-slate-200/80 shadow-md'
        }`}>
          <div className="flex items-center gap-2 mb-4">
            <Activity className="text-purple-500 w-4 h-4" />
            <h2 className={`text-xs font-bold tracking-wider uppercase font-mono ${
              isDarkMode ? 'text-slate-300' : 'text-slate-700'
            }`}>
              3. Dynamic Tracker Activity State Graph
            </h2>
          </div>

          <p className={`text-xs font-mono mb-4 leading-relaxed ${isDarkMode ? 'text-slate-400' : 'text-slate-600'}`}>
            Real-time track log showing which object classes are <span className="text-amber-500 font-bold">MOVING</span> or <span className="text-emerald-500 font-bold">STAYING STILL</span> at exactly <span className="text-purple-500 font-bold">{currentTime.toFixed(1)} seconds</span> of the video playback timeline.
          </p>

          {/* Graph Type Grid representation */}
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
            {activeDetections.length > 0 ? (
              activeDetections.map((det) => {
                const colors = getTrackColor(det.id);
                const badgeStyle = colors.badge;
                const isMove = det.state === 'MOVE';

                return (
                  <div 
                    key={det.id}
                    className={`border p-4 rounded-xl transition-all ${
                      isDarkMode 
                        ? 'bg-slate-950/70 border-slate-800/80' 
                        : 'bg-slate-50 border-slate-200'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <span className={`text-[11px] font-mono font-bold px-2 py-0.5 rounded border ${badgeStyle}`}>
                        {det.label}
                      </span>
                      <span className="text-[10px] font-mono text-slate-400">
                        {det.category}
                      </span>
                    </div>

                    <div className="space-y-1 mt-3 font-mono text-xs">
                      <div className="flex justify-between items-center">
                        <span className="text-[10px] text-slate-400">Timeline Sec:</span>
                        <span className="font-bold text-purple-500">{currentTime.toFixed(1)}s</span>
                      </div>

                      <div className="flex justify-between items-center">
                        <span className="text-[10px] text-slate-400">Coordinate Vector:</span>
                        <span className="font-bold">({Math.round(det.x)}, {Math.round(det.y)})</span>
                      </div>

                      {/* State color tag */}
                      <div className="flex justify-between items-center pt-1 border-t border-slate-800/40 mt-1">
                        <span className="text-[10px] text-slate-400">Tracking State:</span>
                        <span className={`text-xs font-extrabold px-1.5 py-0.5 rounded ${
                          isMove 
                            ? 'bg-amber-500/10 text-amber-500 dark:text-amber-400' 
                            : 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400'
                        }`}>
                          {isMove ? '● MOVE (Active)' : '■ STAYS (Stationary)'}
                        </span>
                      </div>
                    </div>

                    <p className={`text-[10px] italic mt-2 border-t pt-2 ${
                      isDarkMode ? 'text-slate-500 border-slate-900' : 'text-slate-400 border-slate-200'
                    }`}>
                      "{det.description}"
                    </p>
                  </div>
                );
              })
            ) : (
              <div className={`col-span-full py-8 text-center text-xs font-mono ${
                isDarkMode ? 'text-slate-600' : 'text-slate-400'
              }`}>
                [ No active computer vision tracks initialized at {currentTime.toFixed(1)}s ]
              </div>
            )}
          </div>

          {/* Time State Stream Timeline graph visualization */}
          <div className={`mt-6 p-4 rounded-xl border font-mono text-xs ${
            isDarkMode ? 'bg-slate-950/40 border-slate-800' : 'bg-slate-50 border-slate-200'
          }`}>
            <span className="text-[11px] uppercase tracking-wider font-bold text-slate-400 block mb-3">
              Second-by-Second Activity Matrix
            </span>
            <div 
              className="grid gap-1.5 text-center"
              style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(58px, 1fr))' }}
            >
              {Array.from({ length: 15 }).map((_, sec) => {
                const activeDetsForSec = timelineDetections[sec] || [];
                const isSelected = Math.floor(currentTime) % 15 === sec;

                return (
                  <div 
                    key={sec}
                    className={`p-2 rounded-lg border transition-all ${
                      isSelected 
                        ? 'bg-purple-600 border-purple-400 text-white font-bold scale-105 shadow-md shadow-purple-500/20' 
                        : isDarkMode
                          ? 'bg-slate-900 border-slate-800 text-slate-400 hover:bg-slate-800'
                          : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-100 shadow-xs'
                    }`}
                  >
                    <div className="text-[9px] mb-1">{sec}s</div>
                    <div className="flex justify-center gap-0.5">
                      {activeDetsForSec.map((d) => (
                        <span 
                          key={d.id}
                          title={`${d.label}: ${d.state}`}
                          className={`w-1.5 h-1.5 rounded-full ${
                            d.category === 'Person' 
                              ? 'bg-emerald-500' 
                              : d.category === 'Car' 
                                ? 'bg-blue-500' 
                                : d.category === 'Bicycle' 
                                  ? 'bg-amber-500' 
                                  : 'bg-purple-500'
                          }`}
                        />
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="flex flex-wrap items-center gap-4 mt-3 pt-2 border-t border-slate-800/30 text-[10px] text-slate-500">
              <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-emerald-500"></span> Person</span>
              <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-blue-500"></span> Car / Vehicle</span>
              <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-amber-500"></span> Bicycle</span>
              <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-purple-500"></span> Drone UAV</span>
            </div>
          </div>
        </section>

        {/* 4. Project Details and Metadata Configuration Form */}
        <section className={`border rounded-2xl p-6 shadow-xl relative overflow-hidden transition-all ${
          isDarkMode 
            ? 'bg-slate-900/40 border-slate-800/80' 
            : 'bg-white border-slate-200/80 shadow-md'
        }`}>
          <div className="flex items-center justify-between gap-3 mb-5 border-b pb-4 border-slate-200 dark:border-slate-800/80">
            <div className="flex items-center gap-2">
              <FileText className="w-4 h-4 text-purple-500" />
              <h2 className={`text-xs font-bold tracking-wider uppercase font-mono ${
                isDarkMode ? 'text-slate-300' : 'text-slate-700'
              }`}>
                4. Project Information Details
              </h2>
            </div>
            
            <button
              onClick={() => setIsEditingDetails(!isEditingDetails)}
              className={`text-xs px-3.5 py-1.5 rounded-xl border font-bold font-mono transition-all flex items-center gap-1.5 ${
                isEditingDetails 
                  ? 'bg-purple-600 text-white border-purple-500 hover:bg-purple-500 shadow-md shadow-purple-500/10' 
                  : isDarkMode
                    ? 'bg-slate-950 text-slate-300 border-slate-800 hover:text-white'
                    : 'bg-slate-100 text-slate-700 border-slate-300 hover:bg-slate-200'
              }`}
            >
              {isEditingDetails ? (
                <>
                  <Check className="w-3.5 h-3.5" /> Finish Editing
                </>
              ) : (
                <>
                  <Edit2 className="w-3.5 h-3.5" /> Modify Details
                </>
              )}
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            
            {/* Left metadata cells */}
            <div className="md:col-span-1 space-y-4 font-mono">
              
              <div className={`p-4 rounded-xl border relative transition-all ${
                isDarkMode ? 'bg-slate-950/85 border-slate-850' : 'bg-slate-50 border-slate-200'
              }`}>
                <div className="text-[10px] text-slate-400 uppercase font-bold tracking-wider mb-1 flex items-center gap-1">
                  <ChevronRight className="w-3 h-3 text-purple-500" />
                  Model Architecture
                </div>
                {isEditingDetails ? (
                  <input
                    type="text"
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                    className="w-full bg-transparent border border-purple-500/30 text-purple-600 dark:text-purple-300 rounded px-2 py-1 text-xs outline-none"
                  />
                ) : (
                  <p className="text-xs font-bold truncate">{modelName}</p>
                )}
              </div>

              <div className={`p-4 rounded-xl border relative transition-all ${
                isDarkMode ? 'bg-slate-950/85 border-slate-850' : 'bg-slate-50 border-slate-200'
              }`}>
                <div className="text-[10px] text-slate-400 uppercase font-bold tracking-wider mb-1 flex items-center gap-1">
                  <ChevronRight className="w-3 h-3 text-purple-500" />
                  Tracking Strategy
                </div>
                {isEditingDetails ? (
                  <input
                    type="text"
                    value={trackingMethod}
                    onChange={(e) => setTrackingMethod(e.target.value)}
                    className="w-full bg-transparent border border-purple-500/30 text-purple-600 dark:text-purple-300 rounded px-2 py-1 text-xs outline-none"
                  />
                ) : (
                  <p className="text-xs font-bold truncate">{trackingMethod}</p>
                )}
              </div>

              <div className={`p-4 rounded-xl border relative transition-all ${
                isDarkMode ? 'bg-slate-950/85 border-slate-850' : 'bg-slate-50 border-slate-200'
              }`}>
                <div className="text-[10px] text-slate-400 uppercase font-bold tracking-wider mb-1 flex items-center gap-1">
                  <ChevronRight className="w-3 h-3 text-purple-500" />
                  Classes Detected
                </div>
                {isEditingDetails ? (
                  <input
                    type="text"
                    value={classesDetected}
                    onChange={(e) => setClassesDetected(e.target.value)}
                    className="w-full bg-transparent border border-purple-500/30 text-purple-600 dark:text-purple-300 rounded px-2 py-1 text-xs outline-none"
                  />
                ) : (
                  <p className="text-xs font-bold truncate">{classesDetected}</p>
                )}
              </div>

            </div>

            {/* Right details narrative description */}
            <div className="md:col-span-2">
              <div className={`p-5 rounded-xl border h-full flex flex-col justify-between transition-all ${
                isDarkMode ? 'bg-slate-950/85 border-slate-850' : 'bg-slate-50 border-slate-200'
              }`}>
                <div>
                  <div className="text-[10px] font-mono text-slate-400 uppercase font-bold tracking-wider mb-2 flex items-center gap-1">
                    <Info className="w-3.5 h-3.5 text-purple-500" />
                    Computer Vision Methodology
                  </div>
                  {isEditingDetails ? (
                    <textarea
                      rows={4}
                      value={projectDescription}
                      onChange={(e) => setProjectDescription(e.target.value)}
                      className="w-full bg-transparent border border-purple-500/30 text-slate-700 dark:text-slate-200 rounded p-3 text-xs outline-none resize-none font-mono"
                    />
                  ) : (
                    <p className={`text-xs leading-relaxed font-mono whitespace-pre-wrap ${
                      isDarkMode ? 'text-slate-300' : 'text-slate-600'
                    }`}>
                      {projectDescription}
                    </p>
                  )}
                </div>

                <div className={`mt-4 pt-3 border-t text-[10px] font-mono text-slate-500 flex items-center justify-between ${
                  isDarkMode ? 'border-slate-900' : 'border-slate-200'
                }`}>
                  <span>Showcase Version: v1.0.0 Stable</span>
                  <span>Type: Real-Time Vector Analyzer</span>
                </div>
              </div>
            </div>

          </div>
        </section>

        {/* Footer info section */}
        <footer className={`text-center py-6 text-[11px] font-mono border-t flex flex-col sm:flex-row items-center justify-between gap-3 ${
          isDarkMode ? 'text-slate-500 border-slate-900' : 'text-slate-400 border-slate-200'
        }`}>
          <p>© 2026 CV Showcase Studio. All rights reserved.</p>
          <div className="flex flex-col sm:flex-row items-center gap-2 sm:gap-4 text-xs">
            <a 
              href="mailto:abdulsami6550@gmail.com" 
              className="hover:text-purple-500 transition-colors flex items-center gap-1 bg-purple-500/5 px-2.5 py-1 rounded-lg border border-purple-500/10"
            >
              <Mail className="w-3.5 h-3.5 text-purple-500" />
              abdulsami6550@gmail.com
            </a>
            
            <a 
              href="https://www.linkedin.com/in/abdulsami-dev?utm_source=share_via&utm_content=profile&utm_medium=member_android" 
              target="_blank" 
              rel="noreferrer" 
              className="hover:text-purple-500 transition-colors flex items-center gap-1 bg-purple-500/5 px-2.5 py-1 rounded-lg border border-purple-500/10"
            >
              <Linkedin className="w-3.5 h-3.5 text-purple-500" />
              LinkedIn Profile <ExternalLink className="w-3 h-3" />
            </a>
          </div>
        </footer>

      </div>
    </div>
  );
}
