import React from "react";
import { LanguagesIcon, MapPinIcon, SmartphoneIcon, UsersRoundIcon } from "lucide-react";

const fieldImage = "/c10cff34-91ad-4e9e-a252-af58f966ed0c.jpg";

export function FieldContext() {
  return (
    <section id="field" className="border-b border-forest/20 bg-paper px-5 py-20 sm:px-8 sm:py-28 lg:px-12">
      <div className="mx-auto grid w-full max-w-[1280px] gap-12 lg:grid-cols-[0.95fr_1.05fr] lg:items-center">
        <figure className="relative border border-forest/25 bg-paper-light p-3 sm:p-4">
          <img src={fieldImage} alt="A farmer examining a tomato leaf in a Tamil Nadu field" className="aspect-[3/2] w-full object-cover sepia-[0.12]" />
          <figcaption className="flex items-center justify-between gap-4 border-t border-forest/20 px-1 pt-4">
            <span className="font-body text-sm italic text-ink/60">Designed to move from competition table to field visit.</span>
            <span className="shrink-0 font-mono text-[8px] uppercase tracking-[0.14em] text-ink/45">Tamil Nadu · IN</span>
          </figcaption>
          <span className="absolute -left-3 -top-3 h-10 w-10 border-l border-t border-rust" aria-hidden="true" />
          <span className="absolute -bottom-3 -right-3 h-10 w-10 border-b border-r border-rust" aria-hidden="true" />
        </figure>

        <div>
          <p className="section-index">Designed for the field · 03</p>
          <h2 className="mt-4 font-display text-5xl font-medium leading-[0.96] tracking-[-0.035em] text-forest sm:text-6xl">Trust travels through people, not just models.</h2>
          <p className="mt-6 max-w-2xl font-body text-xl leading-relaxed text-ink/70">Cambium is being shaped for the people who stand between a worrying leaf and a treatment decision: farmers, extension officers, and Common Service Centre operators.</p>

          <div className="mt-9 grid gap-px border border-forest/20 bg-forest/20 sm:grid-cols-2">
            <FieldNote icon={SmartphoneIcon} title="Phone-first capture" text="Large touch targets and camera access for use beside the crop." />
            <FieldNote icon={LanguagesIcon} title="Tamil + English" text="Plain evidence language designed to be translated without losing meaning." />
            <FieldNote icon={UsersRoundIcon} title="Shared decisions" text="A report that can be shown to an officer, not a black-box verdict." />
            <FieldNote icon={MapPinIcon} title="Local context next" text="Weather, crop stage, and district guidance can strengthen future versions." />
          </div>
        </div>
      </div>
    </section>);

}

type IconType = React.ComponentType<{className?: string;strokeWidth?: number;"aria-hidden"?: boolean;}>;

function FieldNote({ icon: Icon, title, text }: {icon: IconType;title: string;text: string;}) {
  return (
    <div className="bg-paper-light p-5 sm:p-6">
      <Icon aria-hidden="true" className="h-5 w-5 text-rust" strokeWidth={1.5} />
      <h3 className="mt-5 font-display text-2xl text-forest">{title}</h3>
      <p className="mt-2 font-body text-[15px] leading-relaxed text-ink/65">{text}</p>
    </div>);

}