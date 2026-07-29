import React from "react";
import { MenuIcon, MicroscopeIcon } from "lucide-react";

type HeaderProps = {
  onOpenDemo: () => void;
};

export function Header({ onOpenDemo }: HeaderProps) {
  return (
    <header className="relative z-30 border-b border-forest/20 bg-paper/95">
      <div className="mx-auto flex h-16 w-full max-w-[1440px] items-center justify-between px-5 sm:h-[72px] sm:px-8 lg:px-12">
        <a href="#top" className="group flex items-center gap-3 focus:outline-none focus-visible:ring-2 focus-visible:ring-rust focus-visible:ring-offset-4 focus-visible:ring-offset-paper">
          <span className="flex h-9 w-9 items-center justify-center border border-forest bg-forest text-paper transition-colors group-hover:bg-rust">
            <MicroscopeIcon aria-hidden="true" className="h-[18px] w-[18px]" strokeWidth={1.6} />
          </span>
          <span>
            <span className="block font-display text-[22px] font-semibold leading-none tracking-[-0.02em] text-forest">Cambium</span>
            <span className="mt-1 hidden font-mono text-[8px] uppercase tracking-[0.18em] text-ink/55 sm:block">Explainable crop diagnosis</span>
          </span>
        </a>

        <nav aria-label="Primary navigation" className="hidden items-center gap-7 md:flex">
          <a className="journal-link" href="#diagnose">Diagnose</a>
          <a className="journal-link" href="#method">Method</a>
          <a className="journal-link" href="#field">Field use</a>
          <button type="button" onClick={onOpenDemo} className="border border-forest bg-forest px-5 py-2.5 font-mono text-[10px] uppercase tracking-[0.16em] text-paper transition-colors hover:bg-rust focus:outline-none focus-visible:ring-2 focus-visible:ring-rust focus-visible:ring-offset-2 focus-visible:ring-offset-paper">
            Examine a leaf
          </button>
        </nav>

        <a href="#diagnose" aria-label="Open diagnosis demo" className="flex h-10 w-10 items-center justify-center border border-forest/30 text-forest focus:outline-none focus-visible:ring-2 focus-visible:ring-rust md:hidden">
          <MenuIcon aria-hidden="true" className="h-5 w-5" strokeWidth={1.5} />
        </a>
      </div>
    </header>);

}