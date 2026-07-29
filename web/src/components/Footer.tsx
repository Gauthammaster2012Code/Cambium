import React from "react";
import { MicroscopeIcon } from "lucide-react";

export function Footer() {
  return (
    <footer className="bg-paper-deep px-5 py-10 sm:px-8 lg:px-12">
      <div className="mx-auto flex w-full max-w-[1280px] flex-col gap-8 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <div className="flex items-center gap-3 text-forest">
            <MicroscopeIcon aria-hidden="true" className="h-5 w-5" strokeWidth={1.5} />
            <span className="font-display text-3xl font-medium">Cambium</span>
          </div>
          <p className="mt-3 max-w-md font-body text-sm leading-relaxed text-ink/55">An explainable plant disease diagnosis prototype for Home Scientist 2026, evaluated at IIT Madras.</p>
        </div>
        <div className="sm:text-right">
          <p className="font-mono text-[9px] uppercase tracking-[0.17em] text-rust">Built in Tamil Nadu · 2026</p>
          <p className="mt-2 font-body text-sm text-ink/50">For demonstration and research—not a substitute for agronomic advice.</p>
        </div>
      </div>
    </footer>);

}