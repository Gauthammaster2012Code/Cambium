import React, { useCallback } from "react";

import { DiagnosisDemo } from "./components/DiagnosisDemo";
import { FieldContext } from "./components/FieldContext";
import { Footer } from "./components/Footer";
import { Header } from "./components/Header";
import { Hero } from "./components/Hero";
import { Methodology } from "./components/Methodology";

export function App() {
  const openDemo = useCallback(() => {
    document.getElementById("diagnose")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  return (
    <div className="min-h-screen w-full bg-paper text-ink">
      <Header onOpenDemo={openDemo} />
      <main>
        <Hero />
        <DiagnosisDemo />
        <Methodology />
        <FieldContext />
      </main>
      <Footer />
    </div>);

}