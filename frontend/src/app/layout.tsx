import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "SentinelFusion - OSINT Intelligence Dashboard",
  description:
    "AI-Powered Open Source Intelligence Fusion Engine for threat analysis and situational awareness",
};

/** Placeholder auth check - will be replaced with real JWT validation */
function AuthWrapper({ children }: { children: React.ReactNode }) {
  // TODO: Implement real authentication check with JWT token validation
  // Will redirect to /login if no valid session exists
  return <>{children}</>;
}

/** Navigation shell for the analyst dashboard */
function NavigationShell({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex h-screen overflow-hidden">
      {/* Sidebar Navigation */}
      <aside className="hidden w-64 flex-shrink-0 border-r border-border bg-card md:flex md:flex-col">
        {/* Logo / Brand */}
        <div className="flex h-16 items-center border-b border-border px-6">
          <h1 className="text-lg font-bold text-primary">SentinelFusion</h1>
        </div>

        {/* Navigation Links */}
        <nav className="flex-1 space-y-1 px-3 py-4">
          <NavLink href="/dashboard" label="Dashboard" icon="grid" />
          <NavLink href="/dashboard/graph" label="Knowledge Graph" icon="share-2" />
          <NavLink href="/dashboard/alerts" label="Alerts" icon="bell" />
          <NavLink href="/dashboard/entities" label="Entities" icon="users" />
          <NavLink href="/dashboard/reports" label="Reports" icon="file-text" />
          <NavLink href="/dashboard/pipelines" label="Pipelines" icon="activity" />
        </nav>

        {/* Connection Status Indicator */}
        <div className="border-t border-border p-4">
          <div className="flex items-center gap-2 text-sm text-muted-foreground">
            <span className="h-2 w-2 rounded-full bg-green-500" />
            <span>Connected</span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex flex-1 flex-col overflow-hidden">
        {/* Top Header Bar */}
        <header className="flex h-16 items-center justify-between border-b border-border bg-card px-6">
          <div className="flex items-center gap-4">
            {/* Mobile menu button */}
            <button
              className="rounded-md p-2 text-muted-foreground hover:bg-accent md:hidden"
              aria-label="Open navigation menu"
            >
              <svg
                className="h-5 w-5"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M4 6h16M4 12h16M4 18h16"
                />
              </svg>
            </button>
            {/* Search placeholder */}
            <div className="hidden sm:block">
              <input
                type="text"
                placeholder="Search entities, alerts..."
                className="h-9 w-64 rounded-md border border-input bg-background px-3 text-sm placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-ring"
              />
            </div>
          </div>

          {/* User actions */}
          <div className="flex items-center gap-3">
            <button
              className="relative rounded-md p-2 text-muted-foreground hover:bg-accent"
              aria-label="View notifications"
            >
              <svg
                className="h-5 w-5"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M15 17h5l-1.405-1.405A2.032 2.032 0 0118 14.158V11a6.002 6.002 0 00-4-5.659V5a2 2 0 10-4 0v.341C7.67 6.165 6 8.388 6 11v3.159c0 .538-.214 1.055-.595 1.436L4 17h5m6 0v1a3 3 0 11-6 0v-1m6 0H9"
                />
              </svg>
              {/* Notification badge */}
              <span className="absolute right-1 top-1 h-2 w-2 rounded-full bg-destructive" />
            </button>
            <div className="h-8 w-8 rounded-full bg-primary text-center text-sm font-medium leading-8 text-primary-foreground">
              A
            </div>
          </div>
        </header>

        {/* Page Content */}
        <main className="flex-1 overflow-auto p-6">{children}</main>
      </div>
    </div>
  );
}

/** Individual navigation link component */
function NavLink({
  href,
  label,
  icon,
}: {
  href: string;
  label: string;
  icon: string;
}) {
  return (
    <a
      href={href}
      className="flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
    >
      <span className="text-xs">{icon}</span>
      <span>{label}</span>
    </a>
  );
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className={inter.className}>
        <AuthWrapper>
          <NavigationShell>{children}</NavigationShell>
        </AuthWrapper>
      </body>
    </html>
  );
}
