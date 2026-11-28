import {
  createHttpClient,
  createMockClient,
  DemoApiError,
  type DemoClient,
  type DemoSample,
  type DemoSchema,
  type ExploreData,
  type Inputs,
  type Prediction,
} from "@srikarbolleddu/ml-demo-kit";
import fixture from "./fixture.json";

const samples = fixture.samples as DemoSample[];
const predictions = fixture.predictions as Prediction[];

/** The recorded prediction for an example image; uploads need the live model. */
function recordedPrediction(inputs: Inputs): Prediction {
  const index = samples.findIndex((s) => s.inputs.image === inputs.image);
  if (index < 0) {
    throw new DemoApiError(
      "server",
      "Uploads need the live model, which isn't connected yet. Try one of the examples.",
    );
  }
  return predictions[index]!;
}

const apiUrl = import.meta.env.VITE_DEMO_API_URL as string | undefined;

/** The live API when configured at build time; otherwise responses recorded from it. */
export const isLive = Boolean(apiUrl);

export const client: DemoClient = apiUrl
  ? createHttpClient(apiUrl)
  : createMockClient(
      {
        schema: fixture.schema as DemoSchema,
        samples,
        explore: fixture.explore as ExploreData,
        predict: recordedPrediction,
      },
      250,
    );
