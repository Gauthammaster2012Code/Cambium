import React from "react";
import { ArrowDownIcon, ScanSearchIcon } from "lucide-react";
import { motion, Variants } from "framer-motion";

const specimenImage = "/b0dc6cb9-3d21-4a67-ab5b-15e9f6ae0a8c.jpg";

const stagger: Variants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.12, delayChildren: 0.12 } }
};

const rise: Variants = {
  hidden: { opacity: 0, y: 18 },
  show: { opacity: 1, y: 0, transition: { duration: 0.72, ease: [0.22, 1, 0.36, 1] } }
};

export function Hero() {
  return (
    <section id="top" className="relative overflow-hidden border-b border-forest/20">
      <div aria-hidden="true" className="absolute inset-0 paper-grid opacity-45" />
      <div className="relative mx-auto grid min-h-[calc(100vh-4rem)] w-full max-w-[1440px] items-center gap-12 px-5 py-14 sm:px-8 sm:py-20 lg:grid-cols-[1.02fr_0.98fr] lg:px-12 lg:py-16">
        <motion.div variants={stagger} initial="hidden" animate="show" className="relative z-10 max-w-3xl">
          <motion.div variants={rise} className="mb-7 flex flex-wrap items-center gap-3">
            <span className="border border-rust/45 bg-rust/5 px-3 py-1.5 font-mono text-[9px] uppercase tracking-[0.18em] text-rust">Home Scientist 2026</span>
            <span className="font-mono text-[9px] uppercase tracking-[0.16em] text-ink/55">For evaluation at IIT Madras</span>
          </motion.div>

          <motion.p variants={rise} className="mb-3 font-mono text-[10px] uppercase tracking-[0.25em] text-forest/70">Field diagnosis · Record 001</motion.p>
          <motion.h1 variants={rise} className="max-w-[760px] font-display text-[clamp(3.5rem,8.5vw,7.6rem)] font-medium leading-[0.82] tracking-[-0.055em] text-forest">
            See the disease.<br />
            <em className="font-light text-rust">See the reason.</em>
          </motion.h1>
          <motion.p variants={rise} className="mt-8 max-w-xl font-body text-[20px] leading-[1.55] text-ink/78 sm:text-[23px]">
            Farmers need more than a prediction. Cambium examines a leaf, identifies likely disease, and shows the visible evidence behind its answer—before the wrong pesticide reaches the field.
          </motion.p>

          <motion.div variants={rise} className="mt-9 flex flex-col gap-3 sm:flex-row">
            <a href="#diagnose" className="group inline-flex min-h-12 items-center justify-center gap-3 bg-forest px-6 py-3 font-mono text-[10px] uppercase tracking-[0.17em] text-paper transition-colors hover:bg-rust focus:outline-none focus-visible:ring-2 focus-visible:ring-rust focus-visible:ring-offset-4 focus-visible:ring-offset-paper">
              Diagnose a specimen
              <ScanSearchIcon aria-hidden="true" className="h-4 w-4" strokeWidth={1.6} />
            </a>
            <a href="#method" className="inline-flex min-h-12 items-center justify-center gap-3 border border-forest/40 px-6 py-3 font-mono text-[10px] uppercase tracking-[0.17em] text-forest transition-colors hover:border-forest hover:bg-forest/5 focus:outline-none focus-visible:ring-2 focus-visible:ring-rust">
              Read the method
              <ArrowDownIcon aria-hidden="true" className="h-4 w-4" strokeWidth={1.6} />
            </a>
          </motion.div>

          <motion.div variants={rise} className="mt-12 grid max-w-xl grid-cols-3 border-y border-forest/20 py-4">
            <HeroDatum value="03" label="Evidence layers" />
            <HeroDatum value="< 10s" label="Demo diagnosis" bordered />
            <HeroDatum value="TA · EN" label="Field languages" />
          </motion.div>
        </motion.div>

        <motion.div initial={{ opacity: 0, x: 28, rotate: 1.4 }} animate={{ opacity: 1, x: 0, rotate: -1.2 }} transition={{ duration: 1, delay: 0.3, ease: [0.22, 1, 0.36, 1] }} className="relative mx-auto w-full max-w-[550px] lg:ml-auto">
          <div className="absolute -left-6 top-[13%] z-20 hidden w-32 -rotate-90 border-y border-gold/50 bg-paper py-2 text-center font-mono text-[8px] uppercase tracking-[0.2em] text-gold-dark lg:block">Solanum lycopersicum</div>
          <figure className="specimen-shadow relative border border-forest/30 bg-paper-light p-3 sm:p-5">
            <div className="relative aspect-[4/5] overflow-hidden bg-paper-deep">
              <img src={specimenImage} alt="Tomato leaf specimen showing concentric brown lesions and yellow margins consistent with early blight" className="h-full w-full object-cover" />
              <div aria-hidden="true" className="absolute left-[39%] top-[26%] h-[18%] w-[23%] rounded-full border border-rust/90 specimen-pulse" />
              <span className="absolute left-3 top-3 bg-paper/90 px-2 py-1 font-mono text-[8px] uppercase tracking-[0.15em] text-ink">CMB–TNEB–001</span>
            </div>
            <figcaption className="grid grid-cols-[1fr_auto] gap-4 border-t border-forest/20 px-1 pb-1 pt-4">
              <div>
                <p className="font-display text-[24px] italic leading-none text-forest">Tomato · Early blight</p>
                <p className="mt-2 font-body text-sm text-ink/60">Concentric lesion pattern, lower foliage</p>
              </div>
              <div className="text-right">
                <p className="font-mono text-[22px] font-medium leading-none text-gold-dark">94.2%</p>
                <p className="mt-2 font-mono text-[8px] uppercase tracking-[0.14em] text-ink/50">Confidence</p>
              </div>
            </figcaption>
          </figure>
          <div className="absolute -bottom-5 -right-2 border border-rust/50 bg-paper px-4 py-3 shadow-[4px_4px_0_var(--rust)] sm:-right-5">
            <p className="font-mono text-[8px] uppercase tracking-[0.16em] text-rust">Model attention</p>
            <p className="mt-1 font-body text-sm text-ink">Lesion centers + chlorotic rings</p>
          </div>
        </motion.div>
      </div>
    </section>);

}

type HeroDatumProps = {value: string;label: string;bordered?: boolean;};

function HeroDatum({ value, label, bordered }: HeroDatumProps) {
  return (
    <div className={`px-3 first:pl-0 ${bordered ? "border-x border-forest/20" : ""}`}>
      <p className="font-mono text-[13px] text-forest sm:text-[15px]">{value}</p>
      <p className="mt-1 font-body text-xs text-ink/55 sm:text-sm">{label}</p>
    </div>);

}