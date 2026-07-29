import React from "react";
import { ArrowRightIcon, EyeIcon, ScanSearchIcon, ScrollTextIcon } from "lucide-react";

const steps = [
{
  number: "01",
  title: "Predict",
  subtitle: "What is it?",
  text: "The model compares the photographed leaf with learned patterns from labelled crop-disease images.",
  evidence: "Output · likely class + confidence",
  icon: ScanSearchIcon
},
{
  number: "02",
  title: "Locate",
  subtitle: "Where did it look?",
  text: "A visual evidence map marks the leaf regions that contributed most strongly to the prediction.",
  evidence: "Output · attention heatmap",
  icon: EyeIcon
},
{
  number: "03",
  title: "Explain",
  subtitle: "Why does it fit?",
  text: "Cambium translates visible signs into plain language and contrasts them with the next-likely diseases.",
  evidence: "Output · evidence + differential",
  icon: ScrollTextIcon
}];


export function Methodology() {
  return (
    <section id="method" className="bg-forest px-5 py-20 text-paper sm:px-8 sm:py-28 lg:px-12">
      <div className="mx-auto w-full max-w-[1280px]">
        <div className="grid gap-8 border-b border-paper/20 pb-10 lg:grid-cols-[0.85fr_1.15fr] lg:items-end">
          <div>
            <p className="font-mono text-[9px] uppercase tracking-[0.2em] text-gold">Method notes · For judges</p>
            <h2 className="mt-4 max-w-xl font-display text-5xl font-medium leading-[0.95] tracking-[-0.035em] sm:text-6xl">A diagnosis with a visible chain of reasoning.</h2>
          </div>
          <p className="max-w-2xl font-body text-xl leading-relaxed text-paper/70 lg:justify-self-end">A useful model should not ask a farmer to trust a score blindly. Cambium’s Explainable Diagnosis Model (EDM) connects every answer to a location, a visible symptom, and a comparison.</p>
        </div>

        <div className="mt-12 grid gap-px bg-paper/20 lg:grid-cols-3">
          {steps.map((step, index) => {
            const Icon = step.icon;
            return (
              <article key={step.number} className="relative bg-forest p-6 sm:p-8">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs text-gold">{step.number} / 03</span>
                  <Icon aria-hidden="true" className="h-6 w-6 text-paper/55" strokeWidth={1.35} />
                </div>
                <p className="mt-12 font-mono text-[9px] uppercase tracking-[0.17em] text-paper/45">{step.subtitle}</p>
                <h3 className="mt-2 font-display text-4xl text-paper">{step.title}</h3>
                <p className="mt-5 min-h-[96px] font-body text-[17px] leading-relaxed text-paper/65">{step.text}</p>
                <div className="mt-6 border-t border-paper/15 pt-4 font-mono text-[8px] uppercase tracking-[0.14em] text-gold">{step.evidence}</div>
                {index < steps.length - 1 && <ArrowRightIcon aria-hidden="true" className="absolute -right-3.5 top-1/2 z-10 hidden h-7 w-7 bg-forest p-1 text-gold lg:block" />}
              </article>);

          })}
        </div>

        <div className="mt-10 flex flex-col gap-4 border border-gold/40 p-5 sm:flex-row sm:items-center sm:justify-between sm:p-6">
          <p className="font-display text-2xl text-paper">Prediction → visual evidence → plain-language explanation</p>
          <span className="shrink-0 font-mono text-[9px] uppercase tracking-[0.16em] text-gold">EDM pipeline · Prototype v0.3</span>
        </div>
      </div>
    </section>);

}