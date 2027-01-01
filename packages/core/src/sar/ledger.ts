import { evaluateAndApplyClueFirewall } from "../clues/firewall.js";
import { LostPersonDigitalTwin, type GhostTwinOptions } from "./ghostTwin.js";
import type {
  ClueFirewallResult,
  FieldClueAssessment,
  GeminiRuntimeReceipt,
  LocalPointMeters,
  LostPersonBehaviorProfile,
  MissionLedgerEntry,
  WeatherConditions,
} from "../types.js";

export interface MissionInitParams {
  twinOptions: GhostTwinOptions;
  initialWeather: WeatherConditions;
  initialStepMinutes: number;
  eventId?: string;
  source?: MissionLedgerEntry["source"];
  title?: string;
  detail?: string;
  unixMs?: number;
}

export interface SearchSegmentLedgerParams {
  from: LocalPointMeters;
  to: LocalPointMeters;
  effectiveSweepWidthMeters: number;
  maxPassPod?: number;
  searcherCallsign: string;
  isAcousticCallout?: boolean;
}

export interface BranchResolvedParams {
  twinOptions: GhostTwinOptions;
  initialWeather: WeatherConditions;
  initialStepMinutes: number;
  title?: string;
  detail?: string;
  unixMs?: number;
}

export interface TdoaUpdateParams {
  estimatedPoint: LocalPointMeters;
  uncertaintyRadiusMeters: number;
  rmsResidualMs?: number;
  isSimulatedDrill?: boolean;
}

type ReplayableOperation =
  | {
      type: "init";
      eventId: string;
      twinOptions: GhostTwinOptions;
      initialWeather: WeatherConditions;
      initialStepMinutes: number;
    }
  | {
      type: "branch_resolved";
      eventId: string;
      twinOptions: GhostTwinOptions;
      initialWeather: WeatherConditions;
      initialStepMinutes: number;
    }
  | {
      type: "step";
      eventId: string;
      dtMinutes: number;
      weather: WeatherConditions;
    }
  | {
      type: "search_segment";
      eventId: string;
      from: LocalPointMeters;
      to: LocalPointMeters;
      effectiveSweepWidthMeters: number;
      maxPassPod?: number;
      searcherCallsign: string;
      isAcousticCallout?: boolean;
    }
  | {
      type: "clue_accepted";
      eventId: string;
      sourceClueEventId?: string;
      clue: FieldClueAssessment;
      forceAccept?: boolean;
      bypassFirewallForMutant?: boolean;
    }
  | {
      type: "tdoa_update";
      eventId: string;
      estimatedPoint: LocalPointMeters;
      uncertaintyRadiusMeters: number;
      sigmaMeters: number;
      isSimulatedDrill?: boolean;
    }
  | {
      type: "retract";
      eventId: string;
      targetEventId: string;
    };

interface PendingClueRecord {
  clue: FieldClueAssessment;
  firewall: ClueFirewallResult;
  source: MissionLedgerEntry["source"];
  receipt?: GeminiRuntimeReceipt;
}

function cloneProfile(profile: LostPersonBehaviorProfile): LostPersonBehaviorProfile {
  return {
    ...profile,
    distanceQuartilesMeters: { ...profile.distanceQuartilesMeters },
  };
}

function cloneTwinOptions(options: GhostTwinOptions): GhostTwinOptions {
  return {
    ...options,
    profile: cloneProfile(options.profile),
    ipp: { ...options.ipp },
  };
}

function cloneWeather(weather: WeatherConditions): WeatherConditions {
  return { ...weather };
}

function clonePoint(point: LocalPointMeters): LocalPointMeters {
  return { eastMeters: point.eastMeters, northMeters: point.northMeters };
}

function cloneClue(clue: FieldClueAssessment): FieldClueAssessment {
  return {
    ...clue,
    location: clonePoint(clue.location),
  };
}

function cloneReceipt(receipt?: GeminiRuntimeReceipt): GeminiRuntimeReceipt | undefined {
  return receipt ? { ...receipt } : undefined;
}

/**
 * Exact Total Variation Distance in [0, 1] between two LostPersonDigitalTwin probability states
 * (including both active poaGrid cells and exitedProbability).
 */
export function computeTotalVariationDistance(
  twinA: LostPersonDigitalTwin,
  twinB: LostPersonDigitalTwin
): number {
  let l1 = Math.abs(twinA.exitedProbability - twinB.exitedProbability);
  const len = Math.max(twinA.poaGrid.length, twinB.poaGrid.length);
  for (let i = 0; i < len; i++) {
    l1 += Math.abs((twinA.poaGrid[i] ?? 0) - (twinB.poaGrid[i] ?? 0));
  }
  return 0.5 * l1;
}

/**
 * Append-only, event-sourced Mission Evidence Ledger (Breakthrough B).
 *
 * Provides:
 * - Monotonic state `revision` incremented on every state-changing commit
 * - Exact-once idempotency via `seenEventIds` (replaying an already-committed eventId is a pure no-op)
 * - Optimistic concurrency (`expectedRevision`) rejecting stale updates without mutating state
 * - Pending uncertain clue governance (`recordClueEvaluation` -> `acceptPendingClue`)
 * - Deterministic retraction (`retractEvent`): rebuilds a fresh `LostPersonDigitalTwin` from `init`
 *   and replays every non-retracted committed operation in exact sequence (total variation <= 1e-9
 *   compared to a clean history without the retracted event).
 */
export class MissionEventLedger {
  private revision = 0;
  private readonly seenEventIds = new Set<string>();
  private readonly entries: MissionLedgerEntry[] = [];
  private readonly entryByEventId = new Map<string, MissionLedgerEntry>();
  private readonly ops: ReplayableOperation[] = [];
  private readonly retractedEventIds = new Set<string>();
  private readonly pendingClues = new Map<string, PendingClueRecord>();
  private readonly acceptedFirewallByEventId = new Map<string, ClueFirewallResult>();

  private initOp: Extract<ReplayableOperation, { type: "init" }> | null = null;
  private lastKnownPos = 0;

  recordInit(params: MissionInitParams): MissionLedgerEntry {
    const eventId = params.eventId ?? `mission-init-${this.entries.length + 1}`;
    if (this.seenEventIds.has(eventId)) {
      return { ...this.entryByEventId.get(eventId)! };
    }

    const op: Extract<ReplayableOperation, { type: "init" }> = {
      type: "init",
      eventId,
      twinOptions: cloneTwinOptions(params.twinOptions),
      initialWeather: cloneWeather(params.initialWeather),
      initialStepMinutes: params.initialStepMinutes,
    };

    this.initOp = op;
    this.ops.push(op);
    this.revision += 1;
    this.seenEventIds.add(eventId);
    this.lastKnownPos = 0;

    const entry: MissionLedgerEntry = {
      seq: this.entries.length + 1,
      eventId,
      revision: this.revision,
      unixMs: params.unixMs ?? Date.now(),
      kind: "mission_init",
      title: params.title ?? "Mission Digital Twin Initialized",
      detail:
        params.detail ??
        `Initialized ${op.twinOptions.agentCount ?? 10_000} ${op.twinOptions.profile.label} agents (+${op.initialStepMinutes}m initial drift).`,
      source: params.source ?? "system",
      beforePos: 0,
      afterPos: 0,
      totalVariationShift: 0,
      conservationDeviation: 0,
    };

    this.entries.push(entry);
    this.entryByEventId.set(eventId, entry);
    return { ...entry };
  }

  recordBranchResolved(
    eventId: string,
    params: BranchResolvedParams,
    source: MissionLedgerEntry["source"] = "hq_operator"
  ): { entry: MissionLedgerEntry; duplicate: boolean } {
    if (this.seenEventIds.has(eventId)) {
      return { entry: { ...this.entryByEventId.get(eventId)! }, duplicate: true };
    }

    const op: Extract<ReplayableOperation, { type: "branch_resolved" }> = {
      type: "branch_resolved",
      eventId,
      twinOptions: cloneTwinOptions(params.twinOptions),
      initialWeather: cloneWeather(params.initialWeather),
      initialStepMinutes: params.initialStepMinutes,
    };

    this.ops.push(op);
    this.revision += 1;
    this.seenEventIds.add(eventId);

    const beforePos = this.lastKnownPos;
    this.lastKnownPos = 0;

    const entry: MissionLedgerEntry = {
      seq: this.entries.length + 1,
      eventId,
      revision: this.revision,
      unixMs: params.unixMs ?? Date.now(),
      kind: "intake_branch_resolved",
      title: params.title ?? "Witness Branch Resolved",
      detail:
        params.detail ??
        `Resolved behavioral priors to ${op.twinOptions.profile.label} (+${op.initialStepMinutes}m initial drift).`,
      source,
      beforePos,
      afterPos: 0,
      totalVariationShift: 0,
      conservationDeviation: 0,
    };

    this.entries.push(entry);
    this.entryByEventId.set(eventId, entry);
    return { entry: { ...entry }, duplicate: false };
  }

  appendStep(
    eventId: string,
    dtMinutes: number,
    weather: WeatherConditions,
    source: MissionLedgerEntry["source"] = "system",
    meta?: {
      beforePos?: number;
      afterPos?: number;
      conservationDeviation?: number;
      unixMs?: number;
    }
  ): { entry: MissionLedgerEntry; duplicate: boolean } {
    if (this.seenEventIds.has(eventId)) {
      return { entry: { ...this.entryByEventId.get(eventId)! }, duplicate: true };
    }

    const clonedWeather = cloneWeather(weather);
    this.ops.push({
      type: "step",
      eventId,
      dtMinutes,
      weather: clonedWeather,
    });
    this.revision += 1;
    this.seenEventIds.add(eventId);

    const beforePos = meta?.beforePos ?? this.lastKnownPos;
    const afterPos = meta?.afterPos ?? beforePos;
    this.lastKnownPos = afterPos;

    const entry: MissionLedgerEntry = {
      seq: this.entries.length + 1,
      eventId,
      revision: this.revision,
      unixMs: meta?.unixMs ?? Date.now(),
      kind: "step",
      title: `Twin Step (+${dtMinutes} min)`,
      detail: `Advanced agents +${dtMinutes}m (wind ${clonedWeather.windSpeedMps.toFixed(1)} m/s @ ${Math.round(clonedWeather.windBlowingTowardDeg)} deg, ${clonedWeather.tempC.toFixed(1)} C).`,
      source,
      beforePos,
      afterPos,
      totalVariationShift: 0,
      conservationDeviation: meta?.conservationDeviation ?? 0,
    };

    this.entries.push(entry);
    this.entryByEventId.set(eventId, entry);
    return { entry: { ...entry }, duplicate: false };
  }

  appendSearchSegment(
    eventId: string,
    params: SearchSegmentLedgerParams,
    source: MissionLedgerEntry["source"],
    meta?: {
      beforePos?: number;
      afterPos?: number;
      totalVariationShift?: number;
      conservationDeviation?: number;
      unixMs?: number;
      kind?: "search_segment" | "offline_packet_merged";
    }
  ): { entry: MissionLedgerEntry; duplicate: boolean } {
    if (this.seenEventIds.has(eventId)) {
      return { entry: { ...this.entryByEventId.get(eventId)! }, duplicate: true };
    }

    const from = clonePoint(params.from);
    const to = clonePoint(params.to);
    this.ops.push({
      type: "search_segment",
      eventId,
      from,
      to,
      effectiveSweepWidthMeters: params.effectiveSweepWidthMeters,
      maxPassPod: params.maxPassPod,
      searcherCallsign: params.searcherCallsign,
      isAcousticCallout: params.isAcousticCallout,
    });
    this.revision += 1;
    this.seenEventIds.add(eventId);

    const segLen = Math.hypot(to.eastMeters - from.eastMeters, to.northMeters - from.northMeters);
    const beforePos = meta?.beforePos ?? this.lastKnownPos;
    const afterPos = meta?.afterPos ?? beforePos;
    this.lastKnownPos = afterPos;

    const entry: MissionLedgerEntry = {
      seq: this.entries.length + 1,
      eventId,
      revision: this.revision,
      unixMs: meta?.unixMs ?? Date.now(),
      kind: meta?.kind ?? (source === "offline_packet" ? "offline_packet_merged" : "search_segment"),
      title: params.isAcousticCallout
        ? `Acoustic Callout Sweep (${params.searcherCallsign})`
        : `Search Segment (${params.searcherCallsign})`,
      detail: `${params.searcherCallsign} swept ${Math.round(segLen)}m at W=${Math.round(params.effectiveSweepWidthMeters)}m.`,
      source,
      beforePos,
      afterPos,
      totalVariationShift: meta?.totalVariationShift ?? 0,
      conservationDeviation: meta?.conservationDeviation ?? 0,
    };

    this.entries.push(entry);
    this.entryByEventId.set(eventId, entry);
    return { entry: { ...entry }, duplicate: false };
  }

  appendTdoaUpdate(
    eventId: string,
    params: TdoaUpdateParams,
    source: MissionLedgerEntry["source"],
    meta?: {
      beforePos?: number;
      afterPos?: number;
      totalVariationShift?: number;
      conservationDeviation?: number;
      unixMs?: number;
    }
  ): { entry: MissionLedgerEntry; duplicate: boolean } {
    if (this.seenEventIds.has(eventId)) {
      return { entry: { ...this.entryByEventId.get(eventId)! }, duplicate: true };
    }

    const estimatedPoint = clonePoint(params.estimatedPoint);
    const sigmaMeters = Math.max(48, params.uncertaintyRadiusMeters * 3.5);
    this.ops.push({
      type: "tdoa_update",
      eventId,
      estimatedPoint,
      uncertaintyRadiusMeters: params.uncertaintyRadiusMeters,
      sigmaMeters,
      isSimulatedDrill: params.isSimulatedDrill,
    });
    this.revision += 1;
    this.seenEventIds.add(eventId);

    const beforePos = meta?.beforePos ?? this.lastKnownPos;
    const afterPos = meta?.afterPos ?? beforePos;
    this.lastKnownPos = afterPos;

    const entry: MissionLedgerEntry = {
      seq: this.entries.length + 1,
      eventId,
      revision: this.revision,
      unixMs: meta?.unixMs ?? Date.now(),
      kind: params.isSimulatedDrill ? "tdoa_drill" : "tdoa_measured",
      title: params.isSimulatedDrill
        ? `Simulated TDOA Drill Lock (±${Math.round(params.uncertaintyRadiusMeters)}m)`
        : `Acoustic TDOA Lock (±${Math.round(params.uncertaintyRadiusMeters)}m)`,
      detail: `TDOA lock at (${Math.round(estimatedPoint.eastMeters)}m E, ${Math.round(estimatedPoint.northMeters)}m N)${
        typeof params.rmsResidualMs === "number" ? ` · RMS ${params.rmsResidualMs.toFixed(2)}ms` : ""
      }.`,
      source,
      beforePos,
      afterPos,
      totalVariationShift: meta?.totalVariationShift ?? 0,
      conservationDeviation: meta?.conservationDeviation ?? 0,
    };

    this.entries.push(entry);
    this.entryByEventId.set(eventId, entry);
    return { entry: { ...entry }, duplicate: false };
  }

  recordClueEvaluation(
    eventId: string,
    clue: FieldClueAssessment,
    firewall: ClueFirewallResult,
    source: MissionLedgerEntry["source"],
    receipt?: GeminiRuntimeReceipt,
    expectedRevision?: number,
    meta?: {
      beforePos?: number;
      afterPos?: number;
      conservationDeviation?: number;
      unixMs?: number;
    }
  ): { entry: MissionLedgerEntry; duplicate: boolean; staleRevision: boolean } {
    // 1. Exact-once idempotency first
    if (this.seenEventIds.has(eventId)) {
      return {
        entry: { ...this.entryByEventId.get(eventId)! },
        duplicate: true,
        staleRevision: false,
      };
    }

    const beforePos = meta?.beforePos ?? this.lastKnownPos;
    const afterPos = meta?.afterPos ?? beforePos;

    // 2. Optimistic concurrency gate: reject stale revision without mutating ledger or twin
    if (expectedRevision !== undefined && expectedRevision !== this.revision) {
      const rejectedEntry: MissionLedgerEntry = {
        seq: this.entries.length,
        eventId,
        revision: this.revision,
        unixMs: meta?.unixMs ?? Date.now(),
        kind: "clue_evaluated",
        title: `Stale Revision Rejected (${clue.clueId})`,
        detail: `Rejected clue "${clue.description}": expected revision ${expectedRevision}, current revision is ${this.revision}.`,
        source,
        disposition: firewall.disposition,
        receipt: cloneReceipt(receipt),
        beforePos,
        afterPos,
        totalVariationShift: 0,
        conservationDeviation: meta?.conservationDeviation ?? 0,
      };
      return { entry: rejectedEntry, duplicate: false, staleRevision: true };
    }

    const clonedClue = cloneClue(clue);
    const clonedFirewall: ClueFirewallResult = { ...firewall };
    const clonedReceipt = cloneReceipt(receipt);
    const isAccepted = clonedFirewall.disposition === "accepted";

    if (isAccepted) {
      const bypassFirewallForMutant = clonedFirewall.appliedLikelihoodRatio > 14.01;
      const forceAccept =
        !bypassFirewallForMutant && clonedFirewall.compositeAuthenticityNoul < 0.72;
      this.ops.push({
        type: "clue_accepted",
        eventId,
        sourceClueEventId: eventId,
        clue: clonedClue,
        forceAccept,
        bypassFirewallForMutant,
      });
      this.revision += 1;
      this.acceptedFirewallByEventId.set(eventId, clonedFirewall);
    } else if (clonedFirewall.disposition === "uncertain_preview") {
      this.pendingClues.set(eventId, {
        clue: clonedClue,
        firewall: clonedFirewall,
        source,
        receipt: clonedReceipt,
      });
    }

    this.seenEventIds.add(eventId);
    this.lastKnownPos = afterPos;

    const title =
      clonedFirewall.disposition === "quarantined"
        ? `Clue Quarantined (${Math.round(clonedFirewall.compositeAuthenticityNoul * 100)}%)`
        : clonedFirewall.disposition === "uncertain_preview"
          ? `Clue Pending Review (${Math.round(clonedFirewall.compositeAuthenticityNoul * 100)}%)`
          : `Verified Clue Accepted (${Math.round(clonedFirewall.compositeAuthenticityNoul * 100)}%)`;

    const entry: MissionLedgerEntry = {
      seq: this.entries.length + 1,
      eventId,
      revision: this.revision,
      unixMs: meta?.unixMs ?? Date.now(),
      kind: isAccepted ? "clue_accepted" : "clue_evaluated",
      title,
      detail: `"${clonedClue.description}" -> disposition=${clonedFirewall.disposition}, LR=${clonedFirewall.appliedLikelihoodRatio.toFixed(2)}x, shift=${(clonedFirewall.totalVariationShift * 100).toFixed(2)}%, preview=${(clonedFirewall.previewTotalVariationShift * 100).toFixed(2)}%.`,
      source,
      disposition: clonedFirewall.disposition,
      receipt: clonedReceipt,
      beforePos,
      afterPos,
      totalVariationShift: clonedFirewall.totalVariationShift,
      conservationDeviation: meta?.conservationDeviation ?? 0,
    };

    this.entries.push(entry);
    this.entryByEventId.set(eventId, entry);
    return { entry: { ...entry }, duplicate: false, staleRevision: false };
  }

  acceptPendingClue(
    clueEventId: string,
    acceptEventId: string,
    twin: LostPersonDigitalTwin
  ): { entry: MissionLedgerEntry | null; firewall: ClueFirewallResult | null } {
    if (this.seenEventIds.has(acceptEventId)) {
      const existingEntry = this.entryByEventId.get(acceptEventId);
      const existingFirewall = this.acceptedFirewallByEventId.get(acceptEventId);
      return {
        entry: existingEntry ? { ...existingEntry } : null,
        firewall: existingFirewall ? { ...existingFirewall } : null,
      };
    }

    if (this.retractedEventIds.has(clueEventId)) {
      return { entry: null, firewall: null };
    }

    const pending = this.pendingClues.get(clueEventId);
    if (!pending) {
      return { entry: null, firewall: null };
    }

    const beforePos = twin.cumulativePos;
    const firewall = evaluateAndApplyClueFirewall(twin, pending.clue, { forceAccept: true });

    // Neutral or sub-neutral clues (composite <= 0.5) stay at LR=1.0 and must not bias the posterior
    if (firewall.disposition !== "accepted") {
      return { entry: null, firewall };
    }

    const afterPos = twin.cumulativePos;
    const conservationDeviation = twin.auditConservation().maxDeviationFromOne;

    this.pendingClues.delete(clueEventId);
    this.ops.push({
      type: "clue_accepted",
      eventId: acceptEventId,
      sourceClueEventId: clueEventId,
      clue: cloneClue(pending.clue),
      forceAccept: true,
    });
    this.revision += 1;
    this.seenEventIds.add(acceptEventId);
    this.lastKnownPos = afterPos;
    this.acceptedFirewallByEventId.set(acceptEventId, { ...firewall });

    const approvedReceipt = pending.receipt
      ? { ...pending.receipt, approvalStatus: "approved" as const }
      : undefined;

    const entry: MissionLedgerEntry = {
      seq: this.entries.length + 1,
      eventId: acceptEventId,
      revision: this.revision,
      unixMs: Date.now(),
      kind: "clue_accepted",
      title: `Commander Accepted Clue (${pending.clue.clueId})`,
      detail: `Accepted "${pending.clue.description}" -> LR=${firewall.appliedLikelihoodRatio.toFixed(2)}x, map shift=${(firewall.totalVariationShift * 100).toFixed(2)}%.`,
      source: "hq_operator",
      disposition: "accepted",
      receipt: approvedReceipt,
      beforePos,
      afterPos,
      totalVariationShift: firewall.totalVariationShift,
      conservationDeviation,
    };

    this.entries.push(entry);
    this.entryByEventId.set(acceptEventId, entry);
    return { entry: { ...entry }, firewall: { ...firewall } };
  }

  retractEvent(
    targetEventId: string,
    retractEventId: string,
    source: MissionLedgerEntry["source"] = "hq_operator"
  ): { twin: LostPersonDigitalTwin; entry: MissionLedgerEntry } {
    if (!this.initOp) {
      throw new Error("MissionEventLedger has not been initialized via recordInit().");
    }

    if (this.seenEventIds.has(retractEventId)) {
      return {
        twin: this.replayTwin(),
        entry: { ...this.entryByEventId.get(retractEventId)! },
      };
    }

    const targetEntry = this.entryByEventId.get(targetEventId);
    if (!targetEntry) {
      throw new Error(`Cannot retract unknown eventId "${targetEventId}".`);
    }
    if (targetEntry.kind === "mission_init") {
      throw new Error("Cannot retract mission_init event.");
    }

    const beforeTwin = this.replayTwin();
    const beforePos = beforeTwin.cumulativePos;

    // Mark target event (and any linked pending/accepted clue pair) as retracted
    this.retractedEventIds.add(targetEventId);
    this.pendingClues.delete(targetEventId);
    if (!targetEntry.retractedByEventId) {
      targetEntry.retractedByEventId = retractEventId;
    }
    if (targetEntry.receipt) {
      targetEntry.receipt = { ...targetEntry.receipt, approvalStatus: "retracted" };
    }

    for (const op of this.ops) {
      if (op.type === "clue_accepted") {
        if (op.sourceClueEventId === targetEventId && op.eventId !== targetEventId) {
          this.retractedEventIds.add(op.eventId);
          const linkedAccept = this.entryByEventId.get(op.eventId);
          if (linkedAccept && !linkedAccept.retractedByEventId) {
            linkedAccept.retractedByEventId = retractEventId;
          }
        } else if (op.eventId === targetEventId && op.sourceClueEventId && op.sourceClueEventId !== targetEventId) {
          this.retractedEventIds.add(op.sourceClueEventId);
          this.pendingClues.delete(op.sourceClueEventId);
          const linkedEval = this.entryByEventId.get(op.sourceClueEventId);
          if (linkedEval && !linkedEval.retractedByEventId) {
            linkedEval.retractedByEventId = retractEventId;
          }
        }
      }
    }

    this.ops.push({
      type: "retract",
      eventId: retractEventId,
      targetEventId,
    });

    const rebuiltTwin = this.replayTwin();
    const afterPos = rebuiltTwin.cumulativePos;
    const totalVariationShift = computeTotalVariationDistance(beforeTwin, rebuiltTwin);
    const conservationDeviation = rebuiltTwin.auditConservation().maxDeviationFromOne;

    this.revision += 1;
    this.seenEventIds.add(retractEventId);
    this.lastKnownPos = afterPos;

    const entry: MissionLedgerEntry = {
      seq: this.entries.length + 1,
      eventId: retractEventId,
      revision: this.revision,
      unixMs: Date.now(),
      kind: "clue_retracted",
      title: `Retracted Event (${targetEventId})`,
      detail: `Deterministically replayed mission from init without "${targetEventId}" (TV restoration shift=${(totalVariationShift * 100).toFixed(2)}%, conservation dev=${conservationDeviation.toExponential(1)}).`,
      source,
      disposition: "retracted",
      beforePos,
      afterPos,
      totalVariationShift,
      conservationDeviation,
    };

    this.entries.push(entry);
    this.entryByEventId.set(retractEventId, entry);
    return { twin: rebuiltTwin, entry: { ...entry } };
  }

  /**
   * Rebuilds a fresh LostPersonDigitalTwin from `init` and deterministically replays every
   * non-retracted committed operation in exact commit sequence.
   */
  replayTwin(): LostPersonDigitalTwin {
    if (!this.initOp) {
      throw new Error("MissionEventLedger has not been initialized via recordInit().");
    }

    let twin: LostPersonDigitalTwin | null = null;

    for (const op of this.ops) {
      if (op.type === "retract") continue;
      if (op.type !== "init" && this.retractedEventIds.has(op.eventId)) continue;

      switch (op.type) {
        case "init": {
          twin = new LostPersonDigitalTwin(cloneTwinOptions(op.twinOptions));
          if (op.initialStepMinutes > 0) {
            twin.stepMinutes(op.initialStepMinutes, cloneWeather(op.initialWeather));
          }
          break;
        }
        case "branch_resolved": {
          twin = new LostPersonDigitalTwin(cloneTwinOptions(op.twinOptions));
          if (op.initialStepMinutes > 0) {
            twin.stepMinutes(op.initialStepMinutes, cloneWeather(op.initialWeather));
          }
          break;
        }
        case "step": {
          if (twin) {
            twin.stepMinutes(op.dtMinutes, cloneWeather(op.weather));
          }
          break;
        }
        case "search_segment": {
          if (twin) {
            twin.applyKoopmanSearchSegment({
              from: clonePoint(op.from),
              to: clonePoint(op.to),
              effectiveSweepWidthMeters: op.effectiveSweepWidthMeters,
              maxPassPod: op.maxPassPod,
            });
          }
          break;
        }
        case "clue_accepted": {
          if (twin) {
            if (op.sourceClueEventId && this.retractedEventIds.has(op.sourceClueEventId)) {
              continue;
            }
            evaluateAndApplyClueFirewall(twin, cloneClue(op.clue), {
              forceAccept: op.forceAccept,
              bypassFirewallForMutant: op.bypassFirewallForMutant,
            });
          }
          break;
        }
        case "tdoa_update": {
          if (twin) {
            const lockPt = op.estimatedPoint;
            const sigma = op.sigmaMeters;
            twin.applyLikelihoodField(
              (e, n) => {
                const d = Math.hypot(e - lockPt.eastMeters, n - lockPt.northMeters);
                return 0.002 + Math.exp(-0.5 * ((d / sigma) ** 2));
              },
              0.001,
              { resampleJitterMeters: Math.max(12, op.uncertaintyRadiusMeters) }
            );
          }
          break;
        }
      }
    }

    if (!twin) {
      throw new Error("MissionEventLedger replay produced no LostPersonDigitalTwin instance.");
    }
    return twin;
  }

  getEntries(): MissionLedgerEntry[] {
    return this.entries.map((entry) => ({
      ...entry,
      receipt: cloneReceipt(entry.receipt),
    }));
  }

  getRevision(): number {
    return this.revision;
  }

  hasEvent(eventId: string): boolean {
    return this.seenEventIds.has(eventId);
  }
}
