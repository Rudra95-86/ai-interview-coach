import { useState } from 'react';
import { Link, Outlet, useLocation } from 'react-router-dom';
import {
  IconLayoutDashboard,
  IconVideo,
  IconCalendarEvent,
  IconMap2,
  IconHistory,
  IconSettings,
  IconLogout,
  IconShieldCheck,
  IconSun,
  IconMoon,
} from '@tabler/icons-react';
import { Sprout } from 'lucide-react';
import { motion } from 'motion/react';
import { useAuth } from '../../context/AuthContext';
import { useTheme } from '../../context/ThemeContext';
import { PredictiveArcBackground } from '../background/PredictiveArcBackground';
import {
  Sidebar,
  SidebarBody,
  SidebarLink,
  useSidebar,
  type Links,
} from '../ui/sidebar';

function BrandHeader() {
  const { open, animate } = useSidebar();
  return (
    <Link
      to="/dashboard"
      className="relative z-20 flex items-center gap-3 py-1.5 px-1 text-[#172033] dark:text-[#E6F0FF] hover:opacity-90 transition-opacity"
    >
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#3B82F6] text-white shadow-xs">
        <Sprout className="h-5 w-5" />
      </div>
      <motion.div
        animate={{
          display: animate ? (open ? 'block' : 'none') : 'block',
          opacity: animate ? (open ? 1 : 0) : 1,
        }}
        transition={{ duration: 0.15 }}
        className="leading-tight whitespace-pre overflow-hidden"
      >
        <span className="block text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
          Interview Coach
        </span>
        <span className="block text-[11px] font-medium text-[#64748B] dark:text-[#8FA1BA]">
          Training Studio
        </span>
      </motion.div>
    </Link>
  );
}

function SidebarThemeAndProfile() {
  const { open, animate } = useSidebar();
  const { user, logout } = useAuth();
  const { isDark, toggleTheme } = useTheme();

  const userInitials = user?.email ? user.email.slice(0, 2).toUpperCase() : 'U';
  const displayName = user?.email ? user.email.split('@')[0] : 'Account';

  const accountLinks: Links[] = [
    {
      label: 'Settings',
      href: '/settings',
      icon: (
        <IconSettings className="h-5 w-5 shrink-0 text-[#64748B] dark:text-[#8FA1BA]" />
      ),
    },
    {
      label: 'Logout',
      href: '#',
      icon: (
        <IconLogout className="h-5 w-5 shrink-0 text-[#64748B] dark:text-[#8FA1BA]" />
      ),
      onClick: logout,
    },
  ];

  return (
    <div className="space-y-2 border-t border-[#DCE3ED] dark:border-[#243247] pt-3">
      {/* Account Links */}
      <div className="flex flex-col gap-1">
        {accountLinks.map((link) => (
          <SidebarLink key={link.label} link={link} />
        ))}
      </div>

      {/* Theme Switcher */}
      <button
        type="button"
        onClick={toggleTheme}
        title={!open ? (isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode') : undefined}
        aria-label={isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
        className="flex w-full items-center justify-start gap-3 py-2.5 px-3 rounded-xl text-sm font-medium text-[#475569] hover:bg-[#EDF2F8] hover:text-[#172033] dark:text-[#8FA1BA] dark:hover:bg-[#1C293B]/75 dark:hover:text-[#E6F0FF] transition-colors cursor-pointer"
      >
        <span className="shrink-0 flex items-center justify-center">
          {isDark ? (
            <IconSun className="h-5 w-5 text-[#7DB2FF]" />
          ) : (
            <IconMoon className="h-5 w-5 text-[#64748B]" />
          )}
        </span>
        <motion.span
          animate={{
            display: animate ? (open ? 'inline-block' : 'none') : 'inline-block',
            opacity: animate ? (open ? 1 : 0) : 1,
          }}
          transition={{ duration: 0.15 }}
          className="text-sm whitespace-pre"
        >
          {isDark ? 'Light Mode' : 'Dark Mode'}
        </motion.span>
      </button>

      {/* Authenticated User Profile */}
      {user?.email && (
        <Link
          to="/settings"
          title={!open ? user.email : undefined}
          className="flex items-center gap-3 px-2 py-2 rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] bg-[#EDF2F8] dark:bg-[#101722]/80 backdrop-blur-sm border border-[#DCE3ED] dark:border-[#243247] hover:border-[#3B82F6] dark:hover:border-[#7DB2FF]/45 transition-colors"
        >
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#3B82F6] text-xs font-bold text-white">
            {userInitials}
          </div>
          <motion.div
            animate={{
              display: animate ? (open ? 'block' : 'none') : 'block',
              opacity: animate ? (open ? 1 : 0) : 1,
            }}
            transition={{ duration: 0.15 }}
            className="min-w-0 overflow-hidden"
          >
            <p className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] truncate">
              {displayName}
            </p>
            <p className="text-[11px] text-[#64748B] dark:text-[#8FA1BA] truncate">
              {user.email}
            </p>
          </motion.div>
        </Link>
      )}
    </div>
  );
}

export default function DashboardLayout() {
  const location = useLocation();
  const { user } = useAuth();
  const [open, setOpen] = useState(false);

  const iconClass = (href: string) => {
    const active =
      location.pathname === href ||
      (href === '/dashboard' && location.pathname === '/');
    return active
      ? 'h-5 w-5 shrink-0 text-[#3B82F6] dark:text-[#7DB2FF]'
      : 'h-5 w-5 shrink-0 text-[#64748B] dark:text-[#8FA1BA]';
  };

  const mainLinks: Links[] = [
    {
      label: 'Dashboard',
      href: '/dashboard',
      icon: <IconLayoutDashboard className={iconClass('/dashboard')} />,
    },
    {
      label: 'Practice',
      href: '/practice',
      icon: <IconVideo className={iconClass('/practice')} />,
    },
    {
      label: 'Training Schedule',
      href: '/schedule',
      icon: <IconCalendarEvent className={iconClass('/schedule')} />,
    },
    {
      label: 'Weakness Map',
      href: '/weakness',
      icon: <IconMap2 className={iconClass('/weakness')} />,
    },
    {
      label: 'Interview History',
      href: '/history',
      icon: <IconHistory className={iconClass('/history')} />,
    },
  ];

  if (user?.is_admin) {
    mainLinks.push({
      label: 'Model Governance',
      href: '/governance',
      icon: <IconShieldCheck className={iconClass('/governance')} />,
    });
  }

  const isResultsRoute = location.pathname.startsWith('/results');

  return (
    <div className="flex flex-col md:flex-row min-h-screen bg-[#F4F6FA] dark:bg-[#05070C] text-[#172033] dark:text-[#E6F0FF] transition-colors duration-200">
      <Sidebar open={open} setOpen={setOpen}>
        <SidebarBody className="justify-between gap-6">
          <div className="flex flex-1 flex-col overflow-x-hidden overflow-y-auto">
            <BrandHeader />
            <nav aria-label="Main Navigation" className="mt-7 flex flex-col gap-1.5">
              {mainLinks.map((link) => (
                <SidebarLink key={link.href} link={link} />
              ))}
            </nav>
          </div>
          <SidebarThemeAndProfile />
        </SidebarBody>
      </Sidebar>

      {/* Main Content Area: resizes automatically with Aceternity sidebar */}
      <div className="relative flex flex-col flex-1 min-w-0">
        <PredictiveArcBackground offsetSidebar={false} />
        <main className="relative z-10 flex-1">
          {isResultsRoute ? (
            <Outlet />
          ) : (
            <div className="w-full max-w-[1600px] mx-auto py-6 sm:py-8 px-6 sm:px-8 lg:px-10 xl:px-12">
              <Outlet />
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
