import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Search, Loader2, X, Check, Briefcase } from 'lucide-react';
import api from '../lib/api';

export interface RoleSuggestion {
  id: number;
  role: string;
  question_count: number;
  category_summary: string;
}

interface RoleAutocompleteProps {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  disabled?: boolean;
}

export default function RoleAutocomplete({
  value,
  onChange,
  placeholder = 'e.g. AI & Machine Learning Engineer',
  disabled = false,
}: RoleAutocompleteProps) {
  const [query, setQuery] = useState(value);
  const [suggestions, setSuggestions] = useState<RoleSuggestion[]>([]);
  const [isOpen, setIsOpen] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [highlightedIndex, setHighlightedIndex] = useState<number>(-1);

  const containerRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  // Sync external value changes to local input state
  useEffect(() => {
    setQuery(value);
  }, [value]);

  const fetchRoles = useCallback(async (searchTerm: string) => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsLoading(true);
    setError(null);

    try {
      const res = await api.get('/roles/search', {
        params: {
          q: searchTerm.trim() || undefined,
          limit: 10,
        },
        signal: controller.signal,
      });
      setSuggestions(res.data?.roles || []);
      setHighlightedIndex(-1);
    } catch (err: unknown) {
      if (err instanceof Error && err.name === 'CanceledError') {
        return; // Ignored aborted request
      }
      console.warn('[RoleAutocomplete] Search request failed:', err);
      setError('Unable to load role suggestions. You can still type a custom role.');
      setSuggestions([]);
    } finally {
      setIsLoading(false);
    }
  }, []);

  // Debounced search on query change
  useEffect(() => {
    if (!isOpen) return;

    const timer = setTimeout(() => {
      void fetchRoles(query);
    }, 200);

    return () => clearTimeout(timer);
  }, [query, isOpen, fetchRoles]);

  // Handle outside clicks to close dropdown
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
        setIsOpen(false);
        setHighlightedIndex(-1);
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = e.target.value;
    setQuery(val);
    onChange(val);
    if (!isOpen) setIsOpen(true);
  };

  const handleSelectRole = (roleName: string) => {
    setQuery(roleName);
    onChange(roleName);
    setIsOpen(false);
    setHighlightedIndex(-1);
    inputRef.current?.focus();
  };

  const handleClear = () => {
    setQuery('');
    onChange('');
    setSuggestions([]);
    setIsOpen(false);
    setHighlightedIndex(-1);
    inputRef.current?.focus();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (!isOpen) {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        setIsOpen(true);
        void fetchRoles(query);
        e.preventDefault();
      }
      return;
    }

    switch (e.key) {
      case 'ArrowDown':
        e.preventDefault();
        setHighlightedIndex((prev) =>
          prev < suggestions.length - 1 ? prev + 1 : 0
        );
        break;
      case 'ArrowUp':
        e.preventDefault();
        setHighlightedIndex((prev) =>
          prev > 0 ? prev - 1 : suggestions.length - 1
        );
        break;
      case 'Enter':
        if (highlightedIndex >= 0 && highlightedIndex < suggestions.length) {
          e.preventDefault();
          handleSelectRole(suggestions[highlightedIndex].role);
        } else {
          setIsOpen(false);
        }
        break;
      case 'Escape':
        e.preventDefault();
        setIsOpen(false);
        setHighlightedIndex(-1);
        break;
      case 'Tab':
        setIsOpen(false);
        break;
    }
  };

  return (
    <div ref={containerRef} className="relative w-full">
      <div className="relative flex items-center">
        <input
          ref={inputRef}
          type="text"
          value={query}
          disabled={disabled}
          onChange={handleInputChange}
          onFocus={() => {
            setIsOpen(true);
            void fetchRoles(query);
          }}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          aria-label="Target role"
          aria-autocomplete="list"
          aria-expanded={isOpen}
          role="combobox"
          className="w-full bg-white dark:bg-[#172233]/65 border border-[#CBD5E1] dark:border-[#243247] hover:border-[#94A3B8] dark:hover:border-[#3B5578] rounded-xl p-3 pr-20 text-sm text-[#172033] dark:text-[#E6F0FF] placeholder:text-[#64748B] dark:placeholder:text-[#8FA1BA] caret-[#2563EB] dark:caret-[#60A5FA] focus:outline-none focus:ring-2 focus:ring-[#2563EB] dark:focus:ring-[#7DB2FF] disabled:bg-slate-100 dark:disabled:bg-[#0B1324] disabled:opacity-60 transition-colors"
        />

        <div className="absolute right-3 flex items-center gap-1.5 text-slate-400 dark:text-[#8FA1BA]">
          {isLoading ? (
            <Loader2 className="w-4 h-4 animate-spin text-[#2563EB] dark:text-[#7DB2FF]" />
          ) : query ? (
            <button
              type="button"
              onClick={handleClear}
              className="p-1 hover:text-slate-600 dark:hover:text-white rounded-full hover:bg-slate-100 dark:hover:bg-[#192B46] transition-colors"
              title="Clear role"
              tabIndex={-1}
            >
              <X className="w-4 h-4" />
            </button>
          ) : (
            <Search className="w-4 h-4" />
          )}
        </div>
      </div>

      {isOpen && (
        <div
          role="listbox"
          className="absolute z-50 left-0 right-0 mt-1.5 bg-white dark:bg-[#172233]/65 border border-slate-200 dark:border-[#243247] rounded-xl shadow-lg max-h-72 overflow-y-auto divide-y divide-slate-100 dark:divide-[#1E3048] focus:outline-none"
        >
          {isLoading && suggestions.length === 0 ? (
            <div className="p-4 text-center text-sm text-slate-500 dark:text-[#8FA1BA] flex items-center justify-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin text-[#2563EB] dark:text-[#7DB2FF]" />
              Searching roles...
            </div>
          ) : error ? (
            <div className="p-3 text-xs text-amber-700 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/40">
              {error}
            </div>
          ) : suggestions.length > 0 ? (
            suggestions.map((item, index) => {
              const isSelected = value.trim().toLowerCase() === item.role.toLowerCase();
              const isHighlighted = highlightedIndex === index;

              return (
                <div
                  key={item.id || item.role}
                  role="option"
                  aria-selected={isSelected}
                  onClick={() => handleSelectRole(item.role)}
                  onMouseEnter={() => setHighlightedIndex(index)}
                  className={`p-3 cursor-pointer flex items-center justify-between text-sm transition-colors ${
                    isHighlighted
                      ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#172033] dark:text-[#E6F0FF]'
                      : isSelected
                      ? 'bg-slate-50 dark:bg-[#101722]/80 backdrop-blur-md text-[#172033] dark:text-[#E6F0FF] font-medium'
                      : 'hover:bg-slate-50 dark:hover:bg-[#1C293B]/75 text-[#172033] dark:text-[#E2E8F0]'
                  }`}
                >
                  <div className="flex items-center gap-2.5 min-w-0 pr-3">
                    <Briefcase className={`w-4 h-4 flex-shrink-0 ${isHighlighted ? 'text-[#2563EB] dark:text-[#7DB2FF]' : 'text-slate-400 dark:text-[#8FA1BA]'}`} />
                    <div className="truncate">
                      <span className="font-medium text-[#172033] dark:text-[#E6F0FF]">{item.role}</span>
                      {item.category_summary && (
                        <span className="ml-2 text-xs text-slate-500 dark:text-[#8FA1BA] hidden sm:inline">
                          ({item.category_summary})
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="flex items-center gap-2 flex-shrink-0">
                    <span className="text-xs px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 font-medium">
                      {item.question_count} Qs
                    </span>
                    {isSelected && (
                      <Check className="w-4 h-4 text-brand-600 flex-shrink-0" />
                    )}
                  </div>
                </div>
              );
            })
          ) : (
            <div className="p-4 text-center text-sm text-slate-500">
              <p className="font-medium text-slate-700">No matching standard role found</p>
              <p className="text-xs text-slate-500 mt-0.5">
                Press enter or proceed to use &quot;{query}&quot; as a custom role.
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

