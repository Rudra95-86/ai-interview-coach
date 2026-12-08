import React, { useState } from 'react';
import { CheckCircle } from 'lucide-react';
import api from '../lib/api';
import { GlowingEffect } from '../components/ui/glowing-effect';

type ParsedJob = {
  title: string;
  parsed_data: {
    required_skills: string[];
  };
};

export default function JobDescription() {
  const [title, setTitle] = useState('');
  const [description, setDescription] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [parsedJob, setParsedJob] = useState<ParsedJob | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsLoading(true);
    try {
      const res = await api.post<ParsedJob>('/jobs/', { title, description_text: description });
      setParsedJob(res.data);
      localStorage.setItem('jobDescription', description.trim());
    } catch (err) {
      console.error(err);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto px-6 py-8">
      <h2 className="text-2xl font-semibold text-[#172033] dark:text-[#E6F0FF] mb-6">Target Role</h2>
      
      {!parsedJob ? (
        <form onSubmit={handleSubmit} className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md p-6 rounded-xl shadow-sm dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="mb-6">
            <h3 className="text-lg font-medium text-[#172033] dark:text-[#E6F0FF]">Add Job Description</h3>
          </div>
          
          <div className="space-y-4">
            <div>
              <label className="block text-sm font-medium text-slate-700 dark:text-[#A6B4C8] mb-1">Job Title</label>
              <input 
                type="text" required value={title} onChange={e => setTitle(e.target.value)}
                className="w-full px-3 py-2 border border-slate-300 dark:border-[#243247] bg-white dark:bg-[#101722]/80 text-[#172033] dark:text-[#E6F0FF] dark:placeholder:text-[#8FA1BA] rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
                placeholder="e.g. Senior Software Engineer"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-slate-700 dark:text-[#A6B4C8] mb-1">Job Description</label>
              <textarea 
                required value={description} onChange={e => setDescription(e.target.value)}
                className="w-full px-3 py-2 border border-slate-300 dark:border-[#243247] bg-white dark:bg-[#101722]/80 text-[#172033] dark:text-[#E6F0FF] dark:placeholder:text-[#8FA1BA] rounded-lg h-48 focus:ring-2 focus:ring-primary-500 outline-none"
                placeholder="Paste the full job description here..."
              />
            </div>
            <button 
              type="submit" disabled={isLoading}
              className="bg-primary-600 hover:bg-primary-700 text-white font-medium px-6 py-2 rounded-lg transition-colors disabled:bg-primary-400"
            >
              {isLoading ? 'Analyzing...' : 'Analyze Role'}
            </button>
          </div>
        </form>
      ) : (
        <div className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md p-6 rounded-xl shadow-sm dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center gap-2 text-emerald-600 dark:text-emerald-400 mb-4">
            <CheckCircle className="w-5 h-5" />
            <span className="font-medium">Job Profile Saved</span>
          </div>
          <h3 className="text-lg font-medium text-[#172033] dark:text-[#E6F0FF] mb-2">{parsedJob.title}</h3>
          <div>
            <label className="block text-sm font-medium text-slate-700 dark:text-[#A6B4C8] mb-1">Target Skills</label>
            <div className="flex flex-wrap gap-2 mt-2">
              {parsedJob.parsed_data.required_skills.map((skill: string) => (
                <span key={skill} className="bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] border border-transparent dark:border-[#243247] px-3 py-1 rounded-full text-sm font-medium">
                  {skill}
                </span>
              ))}
            </div>
          </div>
          <button 
            onClick={() => setParsedJob(null)} 
            className="mt-6 bg-slate-100 dark:bg-[#172233]/65 hover:bg-slate-200 dark:hover:bg-[#1C293B]/75 text-slate-700 dark:text-[#E6F0FF] border border-transparent dark:border-[#243247] font-medium px-4 py-2 rounded-lg transition-colors"
          >
            Enter Another Role
          </button>
        </div>
      )}
    </div>
  );
}