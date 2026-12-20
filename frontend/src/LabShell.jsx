import { useEffect, useState } from "react";
import {
  ArrowRight, BarChart3, FileText, PanelLeftClose, PanelLeftOpen,
  Presentation, SlidersHorizontal, Sparkles, Wand2,
} from "lucide-react";

const sections = [
  {
    label: "Expérience",
    pages: [
      { id: "bruitage", title: "Bruitage", icon: SlidersHorizontal },
      {
        id: "debruitage", title: "Débruitage", icon: Wand2,
        description: "Suivre les étapes du processus inverse. Cette vue utilisera un U-Net entraîné pour prédire le bruit.",
      },
      {
        id: "generation", title: "Génération", icon: Sparkles,
        description: "Générer des chiffres à partir d’un bruit initial avec les poids du DDPM entraîné sur MNIST.",
      },
      {
        id: "comparaison", title: "DDPM et GAN", icon: BarChart3,
        description: "Comparer les images et le temps de génération des deux modèles sur les mêmes conditions de mesure.",
      },
    ],
  },
  {
    label: "Livrables",
    pages: [
      {
        id: "rapport", title: "Rapport", icon: FileText,
        description: "Consulter le rapport PDF avec la méthode, le protocole de comparaison et les résultats, une fois rédigé.",
      },
      {
        id: "presentation", title: "Présentation", icon: Presentation,
        description: "Ouvrir les diapositives et les résultats choisis pour la démonstration, une fois préparés.",
      },
    ],
  },
];

const pages = sections.flatMap((section) => section.pages);
const desktopLayout = "(min-width: 701px)";

function getPage() {
  return pages.find((page) => page.id === window.location.hash.slice(1)) ?? pages[0];
}

export function useLabPage() {
  const [page, setPage] = useState(getPage);
  useEffect(() => {
    const updatePage = () => setPage(getPage());
    window.addEventListener("hashchange", updatePage);
    return () => window.removeEventListener("hashchange", updatePage);
  }, []);
  return page;
}

function ContextLinks({ page }) {
  const section = sections.find(({ pages: items }) => items.includes(page));
  return (
    <nav className="context-links" aria-label={section.label}>
      <h2>{section.label}</h2>
      {section.pages.map(({ id, title, icon: Icon }) => (
        <a key={id} href={`#${id}`} aria-current={page.id === id ? "page" : undefined}>
          <Icon size={15} aria-hidden="true" />
          <span>{title}</span>
        </a>
      ))}
    </nav>
  );
}

export function LabShell({ page, sidebar, headerActions, actions, rightActions, children }) {
  const [sidebarOpen, setSidebarOpen] = useState(() => matchMedia(desktopLayout).matches);
  const ToggleIcon = sidebarOpen ? PanelLeftClose : PanelLeftOpen;
  const toggleLabel = sidebarOpen ? "Masquer le panneau latéral" : "Afficher le panneau latéral";

  useEffect(() => {
    const media = matchMedia(desktopLayout);
    const syncSidebar = (event) => setSidebarOpen(event.matches);
    media.addEventListener("change", syncSidebar);
    return () => media.removeEventListener("change", syncSidebar);
  }, []);

  return (
    <>
      <a className="skip-link" href="#lab" onClick={(event) => {
        event.preventDefault();
        document.getElementById("lab").focus();
      }}>Aller au contenu</a>
      <div className={`app-shell${sidebarOpen ? " with-sidebar" : ""}${rightActions ? " with-right-rail" : ""}`}>
        <header className="app-header">
          <span className="brand-name">Atelier de diffusion</span>
          <div className="header-tools">
            {headerActions}
            <span className="dataset-tag mono">MNIST <span>·</span> DDPM</span>
          </div>
        </header>

        <nav className="tool-rail" aria-label="Étapes du projet">
          <button
            className="sidebar-toggle"
            type="button"
            aria-controls="context-sidebar"
            aria-expanded={sidebarOpen}
            aria-label={toggleLabel}
            title={toggleLabel}
            onClick={() => setSidebarOpen((open) => !open)}
          >
            <ToggleIcon size={17} aria-hidden="true" />
          </button>
          {sections.map(({ label, pages: items }) => (
            <div key={label} className="tool-group" role="group" aria-label={label}>
              {items.map(({ id, title, icon: Icon }) => (
                <a
                  key={id}
                  href={`#${id}`}
                  aria-label={title}
                  aria-current={page.id === id ? "page" : undefined}
                  title={title}
                >
                  <Icon size={17} aria-hidden="true" />
                </a>
              ))}
            </div>
          ))}
        </nav>

        <aside id="context-sidebar" className="context-sidebar" aria-label="Panneau latéral" hidden={!sidebarOpen}>
          {sidebar ?? <ContextLinks page={page} />}
        </aside>

        <main id="lab" className="lab" tabIndex="-1">
          {actions}
          {children}
        </main>

        {rightActions && (
          <aside className="right-tool-rail" aria-label="Actions de diffusion">
            {rightActions}
          </aside>
        )}
      </div>
    </>
  );
}

export function PlannedPage({ page }) {
  const Icon = page.icon;
  return (
    <section className="planned-page">
      <Icon size={22} aria-hidden="true" />
      <div>
        <h2>À venir</h2>
        <p>{page.description}</p>
      </div>
      <a className="secondary-button" href="#bruitage">
        Retour au bruitage <ArrowRight size={14} aria-hidden="true" />
      </a>
    </section>
  );
}
