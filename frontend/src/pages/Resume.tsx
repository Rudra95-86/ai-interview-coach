import React, { useState } from 'react';
import { UploadCloud, CheckCircle, AlertCircle } from 'lucide-react';
import api from '../lib/api';
import { GlowingEffect } from '../components/ui/glowing-effect';

type ResumeProfile = {
  name?: string;
  email?: string;
  skills?: string[];
};

type ResumeUploadResponse = {
  parsed_data: ResumeProfile;
  raw_text: string;
};

export default function Resume() {
  const [file, setFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState('');
  const [profile, setProfile] = useState<ResumeProfile | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setError('');
    }
  };

  const handleUpload = async () => {
    if (!file) return;
    setIsUploading(true);
    setError('');
    
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await api.post<ResumeUploadResponse>('/resume/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      setProfile(res.data.parsed_data);
      localStorage.setItem('resumeText', res.data.raw_text);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to upload resume.');
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto px-6 py-8">
      <h2 className="text-2xl font-semibold text-[#172033] dark:text-[#E6F0FF] mb-6">Resume Intelligence</h2>
      
      {!profile ? (
        <div className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md p-8 rounded-xl shadow-sm dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] text-center">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <UploadCloud className="w-12 h-12 text-[#2563EB] dark:text-[#7DB2FF] mx-auto mb-4" />
          <h3 className="text-lg font-medium text-[#172033] dark:text-[#E6F0FF] mb-2">Upload your Resume</h3>
          <p className="text-sm text-[#64748B] dark:text-[#8FA1BA] mb-6">Supported formats: PDF, DOCX</p>
          
          <input 
            type="file" 
            accept=".pdf,.docx" 
            onChange={handleFileChange} 
            className="hidden" 
            id="resume-upload"
          />
          <label 
            htmlFor="resume-upload" 
            className="cursor-pointer inline-flex items-center justify-center px-4 py-2 border border-slate-300 dark:border-[#243247] rounded-lg text-sm font-medium text-slate-700 dark:text-[#E6F0FF] bg-white dark:bg-[#172233]/65 hover:bg-slate-50 dark:hover:bg-[#1C293B]/75 transition-colors"
          >
            {file ? file.name : 'Select File'}
          </label>
          
          {file && (
            <div className="mt-6">
              <button 
                onClick={handleUpload} 
                disabled={isUploading}
                className="bg-primary-600 hover:bg-primary-700 text-white font-medium px-6 py-2 rounded-lg transition-colors disabled:bg-primary-400"
              >
                {isUploading ? 'Extracting Data...' : 'Process Resume'}
              </button>
            </div>
          )}
          {error && <div className="mt-4 text-red-600 text-sm flex items-center justify-center gap-1"><AlertCircle className="w-4 h-4"/> {error}</div>}
        </div>
      ) : (
        <div className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md p-6 rounded-xl shadow-sm dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center gap-2 text-emerald-600 dark:text-emerald-400 mb-4">
            <CheckCircle className="w-5 h-5" />
            <span className="font-medium">Extraction Successful</span>
          </div>
          
          <div className="space-y-4">
            <div>
              <label className="block text-sm font-medium text-slate-700 dark:text-[#A6B4C8] mb-1">Extracted Name</label>
              <input type="text" defaultValue={profile.name} className="w-full px-3 py-2 border border-slate-300 dark:border-[#243247] bg-white dark:bg-[#101722]/80 text-[#172033] dark:text-[#E6F0FF] rounded-lg" />
            </div>
            <div>
              <label className="block text-sm font-medium text-slate-700 dark:text-[#A6B4C8] mb-1">Email</label>
              <input type="email" defaultValue={profile.email} className="w-full px-3 py-2 border border-slate-300 dark:border-[#243247] bg-white dark:bg-[#101722]/80 text-[#172033] dark:text-[#E6F0FF] rounded-lg" />
            </div>
            <div>
              <label className="block text-sm font-medium text-slate-700 dark:text-[#A6B4C8] mb-1">Detected Skills</label>
              <textarea defaultValue={profile.skills?.join(', ')} className="w-full px-3 py-2 border border-slate-300 dark:border-[#243247] bg-white dark:bg-[#101722]/80 text-[#172033] dark:text-[#E6F0FF] rounded-lg h-20" />
            </div>
            <button 
                onClick={() => setProfile(null)} 
                className="mt-4 bg-slate-100 dark:bg-[#172233]/65 hover:bg-slate-200 dark:hover:bg-[#1C293B]/75 text-slate-700 dark:text-[#E6F0FF] border border-transparent dark:border-[#243247] font-medium px-4 py-2 rounded-lg transition-colors"
              >
                Upload Different Resume
            </button>
          </div>
        </div>
      )}
    </div>
  );
}