import React from "react";
import { href, type AppApi, type Route } from "../App";
import { Icon } from "./ui";

export const Header: React.FC<{ app: AppApi; route: Route; crumb: { project: string; id: string | null } }> = ({
  app,
  route,
  crumb,
}) => {
  const nav: { r: Route; label: string; active: boolean }[] = [
    { r: { page: "new" }, label: "New run", active: route.page === "new" },
    { r: { page: "runs" }, label: "Runs", active: route.page === "runs" || route.page === "run" },
    { r: { page: "atlas" }, label: "Atlas", active: route.page === "atlas" },
    { r: { page: "billing" }, label: "Billing", active: route.page === "billing" },
  ];
  return (
    <header className="topbar">
      <a className="brand" href={href({ page: "new" })} aria-label="DynaLab home">
        <Icon.Logo />
        <span>DynaLab</span>
      </a>
      <div className="crumb">
        {crumb.id ? (
          <>
            {crumb.project}
            <span aria-hidden="true" className="crumb-sep">
              /
            </span>
            <span className="m ink">{crumb.id}</span>
          </>
        ) : (
          crumb.project
        )}
      </div>
      <nav aria-label="Primary" className="nav">
        {nav.map((n) => (
          <a key={n.label} href={href(n.r)} aria-current={n.active ? "page" : undefined}>
            {n.label}
          </a>
        ))}
      </nav>
      <div className="topbar-meta">
        {/* Status chips appear only when something is wrong: healthy state stays quiet. */}
        {!app.isolated && (
          <span className="m meta-item" data-testid="isolation-badge" title="COOP/COEP headers missing: in-browser WASM runs are unavailable">
            <span className="meta-dot warn" aria-hidden="true" />
            Not isolated
          </span>
        )}
        {app.apiHealthy === false && (
          <span className="m meta-item" data-testid="api-badge">
            <span className="meta-dot warn" aria-hidden="true" />
            API offline
          </span>
        )}
        <a className="m meta-credits" href={href({ page: "billing" })} data-testid="credits-badge">
          {app.credits != null ? `${app.credits.toLocaleString("en-US")} vCPU·min left` : "— vCPU·min"}
        </a>
      </div>
    </header>
  );
};
