"use client";
import React, { useState, createContext, useContext, useEffect } from "react";
import { Link, useLocation } from "react-router-dom";
import { AnimatePresence, motion } from "motion/react";
import { IconMenu2, IconX } from "@tabler/icons-react";
import { Sprout } from "lucide-react";
import { cn } from "../../lib/cn";

export interface Links {
  label: string;
  href: string;
  icon: React.JSX.Element | React.ReactNode;
  onClick?: () => void;
}

interface SidebarContextProps {
  open: boolean;
  setOpen: React.Dispatch<React.SetStateAction<boolean>>;
  animate: boolean;
}

const SidebarContext = createContext<SidebarContextProps | undefined>(
  undefined
);

export const useSidebar = () => {
  const context = useContext(SidebarContext);
  if (!context) {
    throw new Error("useSidebar must be used within a SidebarProvider");
  }
  return context;
};

export const SidebarProvider = ({
  children,
  open: openProp,
  setOpen: setOpenProp,
  animate = true,
}: {
  children: React.ReactNode;
  open?: boolean;
  setOpen?: React.Dispatch<React.SetStateAction<boolean>>;
  animate?: boolean;
}) => {
  const [openState, setOpenState] = useState(false);

  const open = openProp !== undefined ? openProp : openState;
  const setOpen = setOpenProp !== undefined ? setOpenProp : setOpenState;

  return (
    <SidebarContext.Provider value={{ open, setOpen, animate }}>
      {children}
    </SidebarContext.Provider>
  );
};

export const Sidebar = ({
  children,
  open,
  setOpen,
  animate,
}: {
  children: React.ReactNode;
  open?: boolean;
  setOpen?: React.Dispatch<React.SetStateAction<boolean>>;
  animate?: boolean;
}) => {
  return (
    <SidebarProvider open={open} setOpen={setOpen} animate={animate}>
      {children}
    </SidebarProvider>
  );
};

export const SidebarBody = (props: React.ComponentProps<typeof motion.div>) => {
  return (
    <>
      <DesktopSidebar {...props} />
      <MobileSidebar {...(props as React.ComponentProps<"div">)} />
    </>
  );
};

export const DesktopSidebar = ({
  className,
  children,
  ...props
}: React.ComponentProps<typeof motion.div>) => {
  const { open, setOpen, animate } = useSidebar();
  return (
    <motion.div
      className={cn(
        "sticky top-0 h-screen px-3 py-4 hidden md:flex md:flex-col shrink-0 border-r transition-colors duration-200 z-30",
        "bg-[#FFFFFF] border-[#DCE3ED] text-[#172033] dark:bg-[#05070C]/90 dark:backdrop-blur-md dark:border-[#243247] dark:text-[#E6F0FF]",
        className
      )}
      animate={{
        width: animate ? (open ? "240px" : "72px") : "240px",
      }}
      transition={{ duration: 0.22, ease: "easeInOut" }}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      {...props}
    >
      {children}
    </motion.div>
  );
};

export const MobileSidebar = ({
  className,
  children,
  ...props
}: React.ComponentProps<"div">) => {
  const { open, setOpen } = useSidebar();

  useEffect(() => {
    if (open) {
      const prev = document.body.style.overflow;
      document.body.style.overflow = "hidden";
      return () => {
        document.body.style.overflow = prev;
      };
    }
  }, [open]);

  return (
    <div
      className={cn(
        "sticky top-0 z-40 h-14 px-4 flex flex-row md:hidden items-center justify-between border-b w-full",
        "bg-[#FFFFFF] border-[#DCE3ED] text-[#172033] dark:bg-[#05070C]/90 dark:backdrop-blur-md dark:border-[#243247] dark:text-[#E6F0FF]"
      )}
      {...props}
    >
      <Link
        to="/dashboard"
        className="flex items-center gap-2.5 text-[#172033] dark:text-[#E6F0FF]"
      >
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#3B82F6] text-white">
          <Sprout className="h-4 w-4" />
        </div>
        <span className="text-sm font-bold">Interview Coach</span>
      </Link>

      <button
        type="button"
        aria-label="Open navigation menu"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="rounded-lg p-2 text-[#172033] dark:text-[#E6F0FF] hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 transition-colors"
      >
        <IconMenu2 className="h-5 w-5" />
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ x: "-100%", opacity: 0 }}
            animate={{ x: 0, opacity: 1 }}
            exit={{ x: "-100%", opacity: 0 }}
            transition={{
              duration: 0.25,
              ease: "easeInOut",
            }}
            className={cn(
              "fixed h-full w-full inset-0 p-6 z-[100] flex flex-col justify-between overflow-y-auto",
              "bg-[#FFFFFF] text-[#172033] dark:bg-[#05070C]/95 dark:backdrop-blur-md dark:text-[#E6F0FF]",
              className
            )}
          >
            <button
              type="button"
              aria-label="Close navigation menu"
              className="absolute right-5 top-5 z-50 rounded-lg p-2 text-[#172033] dark:text-[#E6F0FF] hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 transition-colors"
              onClick={() => setOpen(false)}
            >
              <IconX className="h-5 w-5" />
            </button>
            {children}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export const SidebarLink = ({
  link,
  className,
  isActive: isActiveProp,
  ...props
}: {
  link: Links;
  className?: string;
  isActive?: boolean;
}) => {
  const { open, setOpen, animate } = useSidebar();
  const location = useLocation();
  const active =
    isActiveProp !== undefined
      ? isActiveProp
      : link.href !== "#" &&
        (location.pathname === link.href ||
          (link.href === "/dashboard" && location.pathname === "/"));

  const sharedClasses = cn(
    "flex items-center justify-start gap-3 group/sidebar py-2.5 px-3 rounded-xl transition-colors text-sm font-medium relative",
    active
      ? "bg-[#DCE8FA] text-[#172033] font-semibold dark:bg-[#1746A2]/20 dark:text-[#E6F0FF]"
      : "text-[#475569] hover:bg-[#EDF2F8] hover:text-[#172033] dark:text-[#8FA1BA] dark:hover:bg-[#172233]/75 dark:hover:text-[#E6F0FF]",
    className
  );

  const innerContent = (
    <>
      <span className="shrink-0 flex items-center justify-center">{link.icon}</span>
      <motion.span
        animate={{
          display: animate ? (open ? "inline-block" : "none") : "inline-block",
          opacity: animate ? (open ? 1 : 0) : 1,
        }}
        transition={{ duration: 0.15 }}
        className="text-sm group-hover/sidebar:translate-x-0.5 transition duration-150 whitespace-pre inline-block !p-0 !m-0 truncate"
      >
        {link.label}
      </motion.span>
    </>
  );

  const handleClick = () => {
    if (window.innerWidth < 768) {
      setOpen(false);
    }
    link.onClick?.();
  };

  if (link.onClick && link.href === "#") {
    return (
      <button
        type="button"
        title={!open ? link.label : undefined}
        onClick={handleClick}
        className={cn(sharedClasses, "w-full text-left cursor-pointer")}
        {...(props as React.ButtonHTMLAttributes<HTMLButtonElement>)}
      >
        {innerContent}
      </button>
    );
  }

  return (
    <Link
      to={link.href}
      title={!open ? link.label : undefined}
      onClick={handleClick}
      className={sharedClasses}
      {...props}
    >
      {innerContent}
    </Link>
  );
};

