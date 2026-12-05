/**
 * Browser Web Worker host for `keel-wasm`.
 * Keeps all quantitative compute off the UI main thread and holds a stateful
 * `WasmPortfolioSession` in WASM linear memory for sub-millisecond what-if sliders.
 */

// Expected to sit alongside `wasm-pack --target web` output (`./keel_wasm.js`).
import init, {
  WasmPortfolioSession,
  align_prices_to_returns,
  analyze_market_regime,
  compute_twr,
  correlation_mst,
  effective_number_of_bets,
  factor_backfilled_covariance,
  factor_exposure_regression,
  generate_portfolio_advice,
  hierarchical_risk_parity,
  historical_cvar,
  ledoit_wolf_covariance,
  marginal_hedge_scanner,
  risk_contribution,
  rolling_correlation_regime,
  student_t_cvar,
  tax_aware_rebalance,
} from "./keel_wasm.js";

export type WorkerRequest = {
  id: number;
  method: string;
  args: unknown[];
};

export type WorkerResponse =
  | { id: number; ok: true; result: unknown }
  | { id: number; ok: false; error: string };

let readyPromise: Promise<unknown> | null = null;
let session: WasmPortfolioSession | null = null;

async function ensureReady(): Promise<void> {
  if (!readyPromise) {
    readyPromise = init();
  }
  await readyPromise;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const { id, method, args } = event.data;
  try {
    await ensureReady();
    let result: unknown;

    switch (method) {
      case "session.init": {
        session?.free();
        session = new WasmPortfolioSession(args[0], args[1] as number);
        result = true;
        break;
      }
      case "session.fromSnapshot": {
        session?.free();
        session = WasmPortfolioSession.from_snapshot_json(args[0] as string);
        result = true;
        break;
      }
      case "session.exportSnapshot": {
        if (!session) throw new Error("WasmPortfolioSession not initialized");
        result = session.export_snapshot_json();
        break;
      }
      case "session.riskContribution": {
        if (!session) throw new Error("WasmPortfolioSession not initialized");
        result = session.risk_contribution(new Float64Array(args[0] as number[]));
        break;
      }
      case "session.effectiveNumberOfBets": {
        if (!session) throw new Error("WasmPortfolioSession not initialized");
        result = session.effective_number_of_bets(new Float64Array(args[0] as number[]));
        break;
      }
      case "session.correlationMst": {
        if (!session) throw new Error("WasmPortfolioSession not initialized");
        result = session.correlation_mst();
        break;
      }
      case "session.historicalCvar": {
        if (!session) throw new Error("WasmPortfolioSession not initialized");
        result = session.historical_cvar(
          new Float64Array(args[0] as number[]),
          args[1] as number
        );
        break;
      }
      case "session.studentTCvar": {
        if (!session) throw new Error("WasmPortfolioSession not initialized");
        result = session.student_t_cvar(new Float64Array(args[0] as number[]), args[1]);
        break;
      }
      case "session.hrp": {
        if (!session) throw new Error("WasmPortfolioSession not initialized");
        result = session.hierarchical_risk_parity(args[0]);
        break;
      }
      case "session.taxAwareRebalance": {
        if (!session) throw new Error("WasmPortfolioSession not initialized");
        result = session.tax_aware_rebalance(args[0]);
        break;
      }
      case "alignPricesToReturns":
        result = align_prices_to_returns(args[0], args[1], args[2]);
        break;
      case "computeTwr":
        result = compute_twr(args[0], args[1]);
        break;
      case "ledoitWolfCovariance":
        result = ledoit_wolf_covariance(args[0], args[1] as number);
        break;
      case "factorBackfilledCovariance":
        result = factor_backfilled_covariance(args[0], args[1], args[2], args[3] as number);
        break;
      case "rollingCorrelationRegime":
        result = rolling_correlation_regime(args[0], args[1], args[2]);
        break;
      case "effectiveNumberOfBets":
        result = effective_number_of_bets(args[0], args[1]);
        break;
      case "correlationMst":
        result = correlation_mst(args[0], args[1]);
        break;
      case "riskContribution":
        result = risk_contribution(args[0], args[1]);
        break;
      case "historicalCvar":
        result = historical_cvar(args[0], args[1] as number);
        break;
      case "studentTCvar":
        result = student_t_cvar(args[0], args[1], args[2], args[3]);
        break;
      case "factorExposureRegression":
        result = factor_exposure_regression(
          args[0],
          args[1],
          args[2] as number,
          args[3] as number
        );
        break;
      case "hierarchicalRiskParity":
        result = hierarchical_risk_parity(args[0], args[1]);
        break;
      case "marginalHedgeScanner":
        result = marginal_hedge_scanner(
          args[0],
          args[1],
          args[2],
          args[3] as number,
          args[4] as number,
          args[5] as number
        );
        break;
      case "taxAwareRebalance":
        result = tax_aware_rebalance(args[0], args[1]);
        break;
      case "analyzeMarketRegime":
        result = analyze_market_regime(args[0]);
        break;
      case "generatePortfolioAdvice":
        result = generate_portfolio_advice(args[0]);
        break;
      default:
        throw new Error(`Unknown keel worker method: ${method}`);
    }

    const reply: WorkerResponse = { id, ok: true, result };
    self.postMessage(reply);
  } catch (err) {
    const reply: WorkerResponse = {
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(reply);
  }
};
