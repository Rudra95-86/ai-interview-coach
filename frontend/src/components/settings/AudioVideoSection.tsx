import { useState, useEffect, useRef, useCallback } from 'react';
import { Volume2, Globe, AlertCircle, CheckCircle2 } from 'lucide-react';
import api from '../../lib/api';
import { useAuth } from '../../context/AuthContext';
import { SPEECH_LANGUAGES } from '../../lib/interviewConfig';
import { GlowingEffect } from '../ui/glowing-effect';

type PermStatus = 'granted' | 'denied' | 'prompt' | 'unavailable';

export default function AudioVideoSection() {
  const { user, updateUserState } = useAuth();
  const prefs = user?.preferences;

  const [audioDevices, setAudioDevices] = useState<MediaDeviceInfo[]>([]);
  const [videoDevices, setVideoDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedMic, setSelectedMic] = useState(prefs?.preferred_mic_id || '');
  const [selectedCam, setSelectedCam] = useState(prefs?.preferred_camera_id || '');
  const [speechLang, setSpeechLang] = useState(prefs?.speech_language || 'en-US');

  const [micPerm, setMicPerm] = useState<PermStatus>('prompt');
  const [camPerm, setCamPerm] = useState<PermStatus>('prompt');

  const [testingMic, setTestingMic] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [testingCam, setTestingCam] = useState(false);
  const [deviceError, setDeviceError] = useState('');
  const [saveNotice, setSaveNotice] = useState('');

  const micStreamRef = useRef<MediaStream | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number>(0);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const stopMicTest = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
    setTestingMic(false);
    setMicLevel(0);
  }, []);

  const stopCamTest = useCallback(() => {
    if (camStreamRef.current) {
      camStreamRef.current.getTracks().forEach((t) => t.stop());
      camStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setTestingCam(false);
  }, []);

  useEffect(() => {
    const refreshDevicesAndPerms = async () => {
      if (typeof navigator === 'undefined' || !navigator.mediaDevices) {
        setMicPerm('unavailable');
        setCamPerm('unavailable');
        return;
      }
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        setAudioDevices(devices.filter((d) => d.kind === 'audioinput'));
        setVideoDevices(devices.filter((d) => d.kind === 'videoinput'));
      } catch {
        // Ignore enumeration errors before permission
      }

      if ('permissions' in navigator) {
        try {
          const m = await navigator.permissions.query({ name: 'microphone' as PermissionName });
          setMicPerm(m.state as PermStatus);
        } catch {
          // Safari/headless may not support microphone permission query
        }
        try {
          const c = await navigator.permissions.query({ name: 'camera' as PermissionName });
          setCamPerm(c.state as PermStatus);
        } catch {
          // Ignore
        }
      }
    };
    void refreshDevicesAndPerms();
    const handleDeviceChange = () => {
      void refreshDevicesAndPerms();
    };
    navigator.mediaDevices?.addEventListener?.('devicechange', handleDeviceChange);
    return () => {
      navigator.mediaDevices?.removeEventListener?.('devicechange', handleDeviceChange);
      stopMicTest();
      stopCamTest();
    };
  }, [stopMicTest, stopCamTest]);

  const persistDevicePrefs = async (patch: Record<string, string>) => {
    try {
      const res = await api.patch('/auth/preferences', patch);
      updateUserState(res.data);
      setSaveNotice('Device preference saved.');
      window.setTimeout(() => setSaveNotice(''), 2500);
    } catch {
      // Non-blocking
    }
  };

  const handleToggleMicTest = async () => {
    setDeviceError('');
    if (testingMic) {
      stopMicTest();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setMicPerm('unavailable');
      setDeviceError('Browser media capture is unavailable in this environment.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: selectedMic ? { deviceId: { exact: selectedMic } } : true,
      });
      micStreamRef.current = stream;
      setMicPerm('granted');
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);
      setTestingMic(true);

      const tick = () => {
        analyser.getByteTimeDomainData(data);
        let maxDev = 0;
        for (let i = 0; i < data.length; i++) {
          const dev = Math.abs(data[i] - 128);
          if (dev > maxDev) maxDev = dev;
        }
        setMicLevel(Math.min(100, Math.round((maxDev / 64) * 100)));
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);

      const refreshed = await navigator.mediaDevices.enumerateDevices();
      setAudioDevices(refreshed.filter((d) => d.kind === 'audioinput'));
    } catch (err: any) {
      setMicPerm('denied');
      setDeviceError(err?.message || 'Microphone access was denied or no microphone was found.');
    }
  };

  const handleToggleCamTest = async () => {
    setDeviceError('');
    if (testingCam) {
      stopCamTest();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamPerm('unavailable');
      setDeviceError('Camera capture is unavailable in this browser.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: selectedCam ? { deviceId: { exact: selectedCam } } : true,
      });
      camStreamRef.current = stream;
      setCamPerm('granted');
      setTestingCam(true);
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }
      const refreshed = await navigator.mediaDevices.enumerateDevices();
      setVideoDevices(refreshed.filter((d) => d.kind === 'videoinput'));
    } catch (err: any) {
      setCamPerm('denied');
      setDeviceError(err?.message || 'Camera access was denied or no camera was found.');
    }
  };

  const handleSpeakerTest = () => {
    setDeviceError('');
    try {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(523.25, ctx.currentTime);
      gain.gain.setValueAtTime(0.08, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.45);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.45);
      osc.onended = () => void ctx.close().catch(() => {});
    } catch {
      setDeviceError('Audio output playback is unavailable in this browser.');
    }
  };

  const badgeClass = (status: PermStatus) =>
    status === 'granted'
      ? 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 border-emerald-500/30'
      : status === 'denied' || status === 'unavailable'
      ? 'bg-red-500/10 text-red-600 dark:text-red-300 border-red-500/30'
      : 'bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/30';

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Microphone & Speaker Card */}
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-5">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                Microphone &amp; Audio Output
              </h2>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                Test local audio input and speaker playback. Nothing is recorded or uploaded here.
              </p>
            </div>
            <span className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full border capitalize ${badgeClass(micPerm)}`}>
              Mic: {micPerm}
            </span>
          </div>

          <div>
            <label htmlFor="settings-mic-select" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1.5">
              Microphone Device
            </label>
            <select
              id="settings-mic-select"
              value={selectedMic}
              onChange={(e) => {
                setSelectedMic(e.target.value);
                if (testingMic) stopMicTest();
                void persistDevicePrefs({ preferred_mic_id: e.target.value });
              }}
              className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2.5 text-sm text-[#172033] dark:text-[#E6F0FF]"
            >
              <option value="">System Default Microphone</option>
              {audioDevices.map((d, idx) => (
                <option key={d.deviceId || idx} value={d.deviceId}>
                  {d.label || `Microphone ${idx + 1}`}
                </option>
              ))}
            </select>
          </div>

          <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">Live Input Level</span>
              <button type="button" onClick={handleToggleMicTest} className="btn-secondary text-xs px-3 py-1.5">
                {testingMic ? 'Stop Mic Test' : 'Test Microphone'}
              </button>
            </div>
            <div className="h-2.5 w-full rounded-full bg-[#DCE4EF] dark:bg-[#1746A2]/20 overflow-hidden">
              <div
                className="h-full bg-[#3B82F6] dark:bg-[#60A5FA] transition-[width,background-color] duration-75"
                style={{ width: `${micLevel}%` }}
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-1">
            <div>
              <label htmlFor="settings-speech-lang" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1.5">
                <span className="inline-flex items-center gap-1.5">
                  <Globe className="w-3.5 h-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
                  Speech Recognition Language
                </span>
              </label>
              <select
                id="settings-speech-lang"
                value={speechLang}
                onChange={(e) => {
                  setSpeechLang(e.target.value);
                  void persistDevicePrefs({ speech_language: e.target.value });
                }}
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2.5 text-sm text-[#172033] dark:text-[#E6F0FF]"
              >
                {SPEECH_LANGUAGES.map((l) => (
                  <option key={l.value} value={l.value}>
                    {l.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-col justify-end">
              <button type="button" onClick={handleSpeakerTest} className="btn-secondary text-xs px-4 py-2.5 w-full">
                <Volume2 className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                <span>Test Speaker Output</span>
              </button>
            </div>
          </div>
        </div>

        {/* Camera Preview Card */}
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-5">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                Camera Selection &amp; Framing Preview
              </h2>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                Preview closes automatically when you leave Settings.
              </p>
            </div>
            <span className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full border capitalize ${badgeClass(camPerm)}`}>
              Cam: {camPerm}
            </span>
          </div>

          <div>
            <label htmlFor="settings-cam-select" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1.5">
              Camera Device
            </label>
            <select
              id="settings-cam-select"
              value={selectedCam}
              onChange={(e) => {
                setSelectedCam(e.target.value);
                if (testingCam) stopCamTest();
                void persistDevicePrefs({ preferred_camera_id: e.target.value });
              }}
              className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2.5 text-sm text-[#172033] dark:text-[#E6F0FF]"
            >
              <option value="">System Default Camera</option>
              {videoDevices.map((d, idx) => (
                <option key={d.deviceId || idx} value={d.deviceId}>
                  {d.label || `Camera ${idx + 1}`}
                </option>
              ))}
            </select>
          </div>

          <div className="rounded-xl bg-[#080F1E] border border-[#263B57] aspect-video flex items-center justify-center overflow-hidden relative">
            <video
              ref={videoRef}
              muted
              playsInline
              className={`w-full h-full object-cover ${testingCam ? 'block' : 'hidden'}`}
            />
            {!testingCam && (
              <p className="text-xs text-[#8FA1BA] px-4 text-center">
                Camera preview is off. Click &ldquo;Start Camera Preview&rdquo; to check framing.
              </p>
            )}
          </div>

          <div className="flex justify-end">
            <button type="button" onClick={handleToggleCamTest} className="btn-secondary text-xs px-4 py-2">
              {testingCam ? 'Stop Camera Preview' : 'Start Camera Preview'}
            </button>
          </div>
        </div>
      </div>

      {deviceError && (
        <div role="alert" className="flex items-center gap-2 rounded-xl px-4 py-3 text-xs font-medium bg-red-500/10 border border-red-500/30 text-red-700 dark:text-red-300">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{deviceError}</span>
        </div>
      )}

      {saveNotice && (
        <div role="status" className="flex items-center gap-2 rounded-xl px-4 py-3 text-xs font-medium bg-emerald-500/10 border border-emerald-500/30 text-emerald-700 dark:text-emerald-300">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{saveNotice}</span>
        </div>
      )}
    </div>
  );
}

