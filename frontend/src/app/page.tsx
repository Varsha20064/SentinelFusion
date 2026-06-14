import { redirect } from "next/navigation";

/**
 * Root page - redirects to the main dashboard.
 * This ensures analysts land directly on the operational dashboard
 * rather than a landing page.
 */
export default function HomePage() {
  redirect("/dashboard");
}
