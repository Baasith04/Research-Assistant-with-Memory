import type { LucideIcon } from "lucide-react";
import {
  BookOpen,
  Brain,
  FileText,
  FolderKanban,
  GitCompareArrows,
  LayoutDashboard,
  MessageSquare,
  Settings,
  Sparkles,
  UserCircle,
} from "lucide-react";

export interface NavItem {
  label: string;
  href: string;
  icon: LucideIcon;
  description?: string;
}

export interface NavGroup {
  title: string;
  items: NavItem[];
}

export const SIDEBAR_NAV_GROUPS: NavGroup[] = [
  {
    title: "Workspace",
    items: [
      {
        label: "Dashboard",
        href: "/",
        icon: LayoutDashboard,
        description: "Workspace overview and recent activity",
      },
      {
        label: "My Research",
        href: "/research",
        icon: FolderKanban,
        description: "Active research synthesis and notes",
      },
      {
        label: "Literature Vault",
        href: "/sources",
        icon: BookOpen,
        description: "Ingested URLs and indexed chunks",
      },
      {
        label: "AI Research Assistant",
        href: "/assistant",
        icon: Sparkles,
        description: "Grounded Q&A with source citations",
      },
      {
        label: "Source Comparison",
        href: "/comparisons",
        icon: GitCompareArrows,
        description: "Compare 2–10 sources for agreements & gaps",
      },
      {
        label: "Research Reports",
        href: "/reports",
        icon: FileText,
        description: "12-section evidence-backed reports",
      },
    ],
  },
  {
    title: "Personal",
    items: [
      {
        label: "Conversations",
        href: "/conversations",
        icon: MessageSquare,
        description: "Saved research chat threads",
      },
      {
        label: "Personal Memory",
        href: "/memory",
        icon: Brain,
        description: "Preferences & research context",
      },
    ],
  },
  {
    title: "Management",
    items: [
      {
        label: "Settings",
        href: "/settings",
        icon: Settings,
        description: "Workspace and API preferences",
      },
      {
        label: "Profile",
        href: "/profile",
        icon: UserCircle,
        description: "Account & session management",
      },
    ],
  },
];
