/**
 * Typed async client wrapper around `keel-wasm` running in a Web Worker.
 * Drop-in integration for React / Next.js apps (such as Kanso).
 */

import type {
  AdvisorRequest,
  BackfilledCovarianceReport,
  CalendarMode,
  CashFlowTiming,
  CorrelationMst,
  CorrelationRegimeReport,
  CovarianceEstimate,
  CvarReport,
  EffectiveBetsReport,
  FactorExposureReport,
  HedgeCandidateResult,
  HrpResult,
  LinkageMethod,
  MarketRegimeReport,
  MarketSentimentInput,
  PortfolioAdvisoryReport,
  PriceSeries,
  RebalancePlan,
  RebalanceRequest,
  ReturnMatrix,
  ReturnType,
  RiskContributionReport,
  RollingCorrelationConfig,
  StudentTCvarConfig,
  TwrSeries,
  ValuationPoint,
} from "./types";
import type { WorkerResponse } from "./worker";

export * from "./types";

export class KeelWorkerClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<
    number,
    { resolve: (val: unknown) => void; reject: (err: Error) => void }
  >();

  constructor(worker: Worker) {
    this.worker = worker;
    this.worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      const entry = this.pending.get(msg.id);
      if (!entry) return;
      this.pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        entry.reject(new Error(msg.error));
      }
    };
  }

  private call<T>(method: string, ...args: unknown[]): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (val: unknown) => void,
        reject,
      });
      this.worker.postMessage({ id, method, args });
    });
  }

  terminate(): void {
    this.worker.terminate();
    for (const [, p] of this.pending) {
      p.reject(new Error("KeelWorkerClient terminated"));
    }
    this.pending.clear();
  }

  // ---- Stateful WASM Session (Zero re-serialization on interactive sliders) ----

  initSession(returns: ReturnMatrix, annualizationFactor = 252): Promise<boolean> {
    return this.call("session.init", returns, annualizationFactor);
  }

  rehydrateSession(snapshotJson: string): Promise<boolean> {
    return this.call("session.fromSnapshot", snapshotJson);
  }

  exportSessionSnapshot(): Promise<string> {
    return this.call("session.exportSnapshot");
  }

  sessionRiskContribution(weights: number[]): Promise<RiskContributionReport> {
    return this.call("session.riskContribution", weights);
  }

  sessionEffectiveBets(weights: number[]): Promise<EffectiveBetsReport> {
    return this.call("session.effectiveNumberOfBets", weights);
  }

  sessionCorrelationMst(): Promise<CorrelationMst> {
    return this.call("session.correlationMst");
  }

  sessionHistoricalCvar(weights: number[], confidence = 0.95): Promise<CvarReport> {
    return this.call("session.historicalCvar", weights, confidence);
  }

  sessionStudentTCvar(
    weights: number[],
    config?: Partial<StudentTCvarConfig>
  ): Promise<CvarReport> {
    return this.call("session.studentTCvar", weights, config ?? null);
  }

  sessionHrp(linkage: LinkageMethod = "ward"): Promise<HrpResult> {
    return this.call("session.hrp", linkage);
  }

  sessionTaxAwareRebalance(request: RebalanceRequest): Promise<RebalancePlan> {
    return this.call("session.taxAwareRebalance", request);
  }

  // ---- Stateless Quantitative & Advisory Modules ----

  alignPricesToReturns(
    series: PriceSeries[],
    calendar: CalendarMode = { mode: "intersection" },
    returnType: ReturnType = "simple"
  ): Promise<ReturnMatrix> {
    return this.call("alignPricesToReturns", series, calendar, returnType);
  }

  computeTwr(
    points: ValuationPoint[],
    timing: CashFlowTiming = "start_of_period"
  ): Promise<TwrSeries> {
    return this.call("computeTwr", points, timing);
  }

  ledoitWolfCovariance(
    returns: ReturnMatrix,
    annualizationFactor = 252
  ): Promise<CovarianceEstimate> {
    return this.call("ledoitWolfCovariance", returns, annualizationFactor);
  }

  factorBackfilledCovariance(
    series: PriceSeries[],
    factorSeries: PriceSeries[],
    returnType: ReturnType = "simple",
    annualizationFactor = 252
  ): Promise<BackfilledCovarianceReport> {
    return this.call(
      "factorBackfilledCovariance",
      series,
      factorSeries,
      returnType,
      annualizationFactor
    );
  }

  rollingCorrelationRegime(
    returns: ReturnMatrix,
    benchmarkReturns?: number[] | null,
    config?: Partial<RollingCorrelationConfig>
  ): Promise<CorrelationRegimeReport> {
    return this.call(
      "rollingCorrelationRegime",
      returns,
      benchmarkReturns ?? null,
      config ?? null
    );
  }

  factorExposureRegression(
    portfolioReturns: number[],
    factors: ReturnMatrix,
    rollingWindow = 60,
    annualizationFactor = 252
  ): Promise<FactorExposureReport> {
    return this.call(
      "factorExposureRegression",
      portfolioReturns,
      factors,
      rollingWindow,
      annualizationFactor
    );
  }

  marginalHedgeScanner(
    portfolioReturns: ReturnMatrix,
    currentWeights: number[],
    candidates: ReturnMatrix,
    sliceWeight = 0.1,
    riskFreeRateAnnual = 0.04,
    annualizationFactor = 252
  ): Promise<HedgeCandidateResult[]> {
    return this.call(
      "marginalHedgeScanner",
      portfolioReturns,
      currentWeights,
      candidates,
      sliceWeight,
      riskFreeRateAnnual,
      annualizationFactor
    );
  }

  taxAwareRebalance(
    cov: CovarianceEstimate,
    request: RebalanceRequest
  ): Promise<RebalancePlan> {
    return this.call("taxAwareRebalance", cov, request);
  }

  analyzeMarketRegime(input: MarketSentimentInput): Promise<MarketRegimeReport> {
    return this.call("analyzeMarketRegime", input);
  }

  generatePortfolioAdvice(request: AdvisorRequest): Promise<PortfolioAdvisoryReport> {
    return this.call("generatePortfolioAdvice", request);
  }
}
