import { ExplorePanel, ImageDemo } from "@srikarbolleddu/ml-demo-kit";
import { client, isLive } from "./client";

const CASE_STUDY = "https://srikarbolleddu.com/projects/image-classification";
const REPO = "https://github.com/srikarbolleddu/ml-helmet-classifier";
const DATASET = "https://huggingface.co/datasets/Voxel51/hard-hat-detection";

export function App() {
  return (
    <div className="page">
      <nav className="topbar" aria-label="Site">
        <a href={CASE_STUDY}>← Back to the case study</a>
        <a href={REPO} target="_blank" rel="noopener noreferrer">
          View code <span aria-hidden="true">↗</span>
          <span className="visually-hidden"> (opens in a new tab)</span>
        </a>
      </nav>

      <header className="intro">
        <p className="eyebrow">Live demo · Computer vision</p>
        <h1>Is this worker wearing a hard hat?</h1>
        <p>
          A VGG16 network pretrained on everyday photos, adapted with transfer
          learning to spot construction workers without a hard hat. It was
          tested only on site photos it never saw during training, and it shows
          which parts of the image drove its answer. Pick a real example or
          upload your own photo.
        </p>
      </header>

      {!isLive && (
        <p className="notice" role="note">
          Showing predictions recorded from the model. The live model API isn't
          connected yet, so uploads are turned off.
        </p>
      )}

      <section aria-labelledby="try" className="section">
        <h2 id="try">Try it</h2>
        <ImageDemo client={client} hideHeader />
      </section>

      <section aria-labelledby="explore" className="section">
        <h2 id="explore">Explore the model</h2>
        <ExplorePanel client={client} />
      </section>

      <footer className="footer">
        <p>
          Project from the UT Austin Post-Graduate Program in AI &amp; Machine
          Learning, rebuilt from scratch on an openly licensed dataset.
        </p>
        <p>
          Data:{" "}
          <a href={DATASET} target="_blank" rel="noopener noreferrer">
            Hard Hat Workers
          </a>{" "}
          (Northeastern University China, via Voxel51), CC0 1.0. Photos you
          upload are resized in your browser, sent once for a prediction and
          never stored.
        </p>
      </footer>
    </div>
  );
}
