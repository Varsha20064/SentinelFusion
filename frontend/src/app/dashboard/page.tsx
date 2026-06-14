/**
 * Main Dashboard page - serves as the primary analyst workspace.
 * Displays overview of active alerts, threat score summary, and quick access to graph.
 */
export default function DashboardPage() {
  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold tracking-tight">
          Intelligence Dashboard
        </h2>
        <p className="text-sm text-muted-foreground">
          Real-time OSINT Situational Awareness
        </p>
      </div>

      {/* Summary Cards */}
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <SummaryCard title="Active Alerts" value="--" description="Unacknowledged" />
        <SummaryCard title="Entities Tracked" value="--" description="Canonical entities" />
        <SummaryCard title="Critical Threats" value="--" description="Score >= 80" />
        <SummaryCard title="Active Pipelines" value="--" description="Collecting data" />
      </div>

      {/* Placeholder panels */}
      <div className="grid gap-6 md:grid-cols-2">
        <div className="rounded-lg border border-border bg-card p-6">
          <h3 className="mb-4 text-lg font-semibold">Knowledge Graph Preview</h3>
          <div className="flex h-64 items-center justify-center rounded-md border border-dashed border-border text-muted-foreground">
            Graph visualization will render here (Cytoscape.js)
          </div>
        </div>

        <div className="rounded-lg border border-border bg-card p-6">
          <h3 className="mb-4 text-lg font-semibold">Recent Alerts</h3>
          <div className="flex h-64 items-center justify-center rounded-md border border-dashed border-border text-muted-foreground">
            Real-time alert feed will render here
          </div>
        </div>
      </div>
    </div>
  );
}

function SummaryCard({
  title,
  value,
  description,
}: {
  title: string;
  value: string;
  description: string;
}) {
  return (
    <div className="rounded-lg border border-border bg-card p-6">
      <p className="text-sm font-medium text-muted-foreground">{title}</p>
      <p className="mt-1 text-3xl font-bold">{value}</p>
      <p className="mt-1 text-xs text-muted-foreground">{description}</p>
    </div>
  );
}
