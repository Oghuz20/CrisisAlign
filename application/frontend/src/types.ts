export const HUMANITARIAN_CLASSES = [
  "affected_individuals",
  "infrastructure_and_utility_damage",
  "not_humanitarian",
  "other_relevant_information",
  "rescue_volunteering_or_donation_effort",
] as const;

export type HumanitarianClass = (typeof HUMANITARIAN_CLASSES)[number];

export const CLASS_LABELS: Record<HumanitarianClass, string> = {
  affected_individuals: "Affected individuals",
  infrastructure_and_utility_damage: "Infrastructure & utility damage",
  not_humanitarian: "Not humanitarian",
  other_relevant_information: "Other relevant information",
  rescue_volunteering_or_donation_effort: "Rescue, volunteering or donation effort",
};

export const CLASS_COLORS: Record<HumanitarianClass, string> = {
  affected_individuals: "#f472b6",
  infrastructure_and_utility_damage: "#fb923c",
  not_humanitarian: "#94a3b8",
  other_relevant_information: "#38bdf8",
  rescue_volunteering_or_donation_effort: "#34d399",
};

export interface ClassProbability {
  label: string;
  probability: number;
}

export type RiskLevel = "low" | "moderate" | "high";

export interface PairPrediction {
  id: string | null;
  text: string | null;
  image_name: string | null;
  text_label: string | null;
  image_label: string | null;
  text_top_label: string | null;
  image_top_label: string | null;
  text_probs: ClassProbability[];
  image_probs: ClassProbability[];
  disagreement_score: number | null;
  agreement_probability: number | null;
  learned_disagreement_score: number | null;
  label_derived_disagreement_score: number | null;
  score_method: string;
  risk_level: RiskLevel | null;
  is_conflict: boolean;
  text_available: boolean;
  image_available: boolean;
  text_prediction_basis: string | null;
  image_prediction_basis: string | null;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  model_loaded: boolean;
  device: string;
  labels: string[];
  bundle: string;
  conflict_threshold: number;
  error: string | null;
}

export interface BatchResponse {
  count: number;
  ranked: PairPrediction[];
  errors: { id: string; error: string }[];
}

export type ReviewStatus = "pending" | "approved" | "flagged" | "escalated";

export interface ReviewItem {
  uid: string;
  prediction: PairPrediction;
  text: string | null;
  imageName: string | null;
  preview: string | null;
  status: ReviewStatus;
  addedAt: number;
}

export function displayLabel(label: string): string {
  return CLASS_LABELS[label as HumanitarianClass] ?? label.replaceAll("_", " ");
}

export function percent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function missingInputMessage(prediction: PairPrediction): string | null {
  if (!prediction.text_available && !prediction.image_available) return "Add text and image";
  if (!prediction.image_available) return "Text only · Add image";
  if (!prediction.text_available) return "Image only · Add text";
  return null;
}

export function pairDisagreement(prediction: PairPrediction): number | null {
  return prediction.text_available && prediction.image_available ? prediction.disagreement_score : null;
}

export function normalizePrediction(prediction: PairPrediction): PairPrediction {
  const complete = prediction.text_available && prediction.image_available;
  return {
    ...prediction,
    text_label: prediction.text_available ? prediction.text_label : null,
    text_top_label: prediction.text_available ? prediction.text_top_label : null,
    text_probs: prediction.text_available ? prediction.text_probs : [],
    text_prediction_basis: prediction.text_available ? prediction.text_prediction_basis : null,
    image_label: prediction.image_available ? prediction.image_label : null,
    image_top_label: prediction.image_available ? prediction.image_top_label : null,
    image_probs: prediction.image_available ? prediction.image_probs : [],
    image_prediction_basis: prediction.image_available ? prediction.image_prediction_basis : null,
    disagreement_score: complete ? prediction.disagreement_score : null,
    agreement_probability: complete ? prediction.agreement_probability : null,
    learned_disagreement_score: complete ? prediction.learned_disagreement_score : null,
    label_derived_disagreement_score: complete ? prediction.label_derived_disagreement_score : null,
    risk_level: complete ? prediction.risk_level : null,
    is_conflict: complete && prediction.is_conflict,
    score_method: complete ? prediction.score_method : prediction.text_available ? "text_only" : "image_only",
  };
}
