// Counterparty exposure engine: Hull-White 1F (exact simulation) + swap
// portfolio valuation on every path and date + exposure statistics.
// Mirrors python/curve.py, python/hull_white.py and python/swap.py.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace cva {

constexpr double EPS = 1e-10;

struct NSS {
    double b0, b1, b2, b3, tau1, tau2;
    static double h(double t, double tau) {
        double u = t / tau;
        return u > 1e-10 ? (1.0 - std::exp(-u)) / u : 1.0;
    }
    double zero(double t) const {
        double h1 = h(t, tau1), h2 = h(t, tau2);
        return b0 + b1 * h1 + b2 * (h1 - std::exp(-t / tau1)) + b3 * (h2 - std::exp(-t / tau2));
    }
    double lnP(double t) const { return -zero(t) * t; }
};

struct HullWhite {
    double a, sigma;
    NSS curve;
    double B(double t, double T) const { return (1.0 - std::exp(-a * (T - t))) / a; }
    double V(double t, double T) const {
        double tau = T - t;
        return sigma * sigma / (a * a) *
               (tau + 2.0 / a * std::exp(-a * tau) - 0.5 / a * std::exp(-2.0 * a * tau) - 1.5 / a);
    }
    // ln P(t,T) = lnA(t,T) - B(t,T) x(t)
    double lnA(double t, double T) const {
        return curve.lnP(T) - curve.lnP(t) + 0.5 * (V(t, T) - V(0.0, T) + V(0.0, t));
    }
};

struct Trade {
    double notional, fixed_rate, maturity, start;
    bool payer;
    int fixed_freq, float_freq;
};

// Per (trade, date) instructions, precomputed once so the path loop is pure arithmetic.
struct Step {
    bool alive = false;        // t < maturity
    bool forward = false;      // t < start
    bool at_reset = false;     // t is a float reset date
    int fixed_first = 0;       // first fixed coupon (index into trade's list) paid after t
    int pay_u = -1;            // union index of next float payment
    int reset_k = -1;          // grid index of that payment's reset date
};

struct ExposureResult {
    std::vector<double> EE, ENE, PFE, dEE, dENE, EE_gross, dEE_gross, mean_V;
    std::vector<double> V;   // netted portfolio value, row-major (n_paths x n_times), optional
};

class Engine {
public:
    Engine(HullWhite hw, std::vector<double> times, std::vector<Trade> trades)
        : hw_(hw), t_(std::move(times)), tr_(std::move(trades)) {
        if (t_.empty() || std::abs(t_[0]) > EPS) throw std::invalid_argument("times must start at 0");
        build();
    }

    int n_times() const { return (int)t_.size(); }

    // ---- exact simulation of one path's x and log-discount, given normals ----
    void path_from_normals(const double* z1, const double* z2, double* x, double* D) const {
        int nT = n_times();
        double xi = 0.0, I = 0.0;
        x[0] = 0.0; D[0] = 1.0;
        for (int k = 1; k < nT; ++k) {
            const auto& s = step_[k];
            double I_new = I + xi * s.b + s.l21 * z1[k - 1] + s.l22 * z2[k - 1];
            xi = xi * s.e + s.l11 * z1[k - 1];
            I = I_new;
            x[k] = xi;
            D[k] = std::exp(lnD0_[k] - I);
        }
    }

    // ---- netted value of the portfolio on one path, every date ----
    // V_net[k] and gross positive exposure G[k] = sum_i max(V_i,0)
    void value_path(const double* x, double* V_net, double* G, std::vector<double>& P) const {
        int nT = n_times(), nU = (int)u_.size();
        for (int k = 0; k < nT; ++k) {
            // all bond prices P(t_k, U_j) needed at this date
            for (int j = first_u_[k]; j < nU; ++j) P[j] = std::exp(lnA_[k * nU + j] - B_[k * nU + j] * x[k]);
            double net = 0.0, gross = 0.0;
            for (size_t i = 0; i < tr_.size(); ++i) {
                const Step& st = plan_[i * nT + k];
                if (!st.alive) continue;
                const Trade& tr = tr_[i];
                const auto& fx = fixed_u_[i];
                double ann = 0.0;
                for (size_t j = st.fixed_first; j < fx.size(); ++j) ann += P[fx[j]];
                double fix = tr.fixed_rate / tr.fixed_freq * ann;
                double flt;
                double Pmat = P[mat_u_[i]];
                if (st.forward) {
                    flt = P[start_u_[i]] - Pmat;
                } else if (st.at_reset) {
                    flt = 1.0 - Pmat;
                } else {
                    int kr = st.reset_k, jp = st.pay_u;
                    double P_reset_pay = std::exp(lnA_[kr * nU + jp] - B_[kr * nU + jp] * x[kr]);
                    flt = P[jp] / P_reset_pay - Pmat;
                }
                double v = (tr.payer ? 1.0 : -1.0) * tr.notional * (flt - fix);
                net += v;
                gross += std::max(v, 0.0);
            }
            V_net[k] = net;
            G[k] = gross;
        }
    }

    // ---- value a given set of simulated x paths (used to cross-check Python) ----
    std::vector<double> value_paths(const double* x, int n_paths) const {
        int nT = n_times();
        std::vector<double> out((size_t)n_paths * nT), G(nT), P(u_.size());
        for (int p = 0; p < n_paths; ++p)
            value_path(x + (size_t)p * nT, out.data() + (size_t)p * nT, G.data(), P);
        return out;
    }

    // ---- full engine: simulate + value + statistics ----
    ExposureResult run(int n_paths, uint64_t seed, double pfe_q, bool keep_V) const {
        int nT = n_times();
        if (n_paths % 2) ++n_paths;  // antithetic pairs
        std::vector<double> Vall((size_t)n_paths * nT);
        std::vector<double> sEE(nT, 0), sENE(nT, 0), sdEE(nT, 0), sdENE(nT, 0), sG(nT, 0), sdG(nT, 0), sV(nT, 0);

        std::vector<double> z1(nT), z2(nT), nz1(nT), nz2(nT), x(nT), D(nT), V(nT), G(nT), P(u_.size());
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> N01(0.0, 1.0);
        for (int p = 0; p < n_paths; p += 2) {
            for (int k = 0; k < nT - 1; ++k) { z1[k] = N01(rng); z2[k] = N01(rng); nz1[k] = -z1[k]; nz2[k] = -z2[k]; }
            for (int side = 0; side < 2; ++side) {
                path_from_normals(side ? nz1.data() : z1.data(), side ? nz2.data() : z2.data(), x.data(), D.data());
                value_path(x.data(), V.data(), G.data(), P);
                double* row = Vall.data() + (size_t)(p + side) * nT;
                for (int k = 0; k < nT; ++k) {
                    double v = V[k], pos = std::max(v, 0.0), neg = std::min(v, 0.0);
                    row[k] = v;
                    sEE[k] += pos; sENE[k] += neg; sdEE[k] += D[k] * pos; sdENE[k] += D[k] * neg;
                    sG[k] += G[k]; sdG[k] += D[k] * G[k]; sV[k] += v;
                }
            }
        }
        ExposureResult r;
        double inv = 1.0 / n_paths;
        auto scale = [&](std::vector<double>& s) { for (auto& v : s) v *= inv; return s; };
        r.EE = scale(sEE); r.ENE = scale(sENE); r.dEE = scale(sdEE); r.dENE = scale(sdENE);
        r.EE_gross = scale(sG); r.dEE_gross = scale(sdG); r.mean_V = scale(sV);
        r.PFE.assign(nT, 0.0);
        std::vector<double> col(n_paths);
        for (int k = 0; k < nT; ++k) {
            for (int p = 0; p < n_paths; ++p) col[p] = Vall[(size_t)p * nT + k];
            size_t q = (size_t)std::floor(pfe_q * (n_paths - 1));
            std::nth_element(col.begin(), col.begin() + q, col.end());
            r.PFE[k] = std::max(col[q], 0.0);
        }
        if (keep_V) r.V = std::move(Vall);
        return r;
    }

private:
    struct SimStep { double e, l11, l21, l22, b; };
    HullWhite hw_;
    std::vector<double> t_;
    std::vector<Trade> tr_;
    std::vector<double> u_;                       // union of all cash-flow dates
    std::vector<int> first_u_;                    // first union index strictly after t_k
    std::vector<double> lnA_, B_;                 // (n_times x n_union)
    std::vector<std::vector<int>> fixed_u_;       // per trade: union index of fixed dates
    std::vector<int> mat_u_, start_u_;
    std::vector<Step> plan_;                      // (n_trades x n_times)
    std::vector<SimStep> step_;
    std::vector<double> lnD0_;                    // ln P(0,t) - V(0,t)/2

    int find_u(double d) const {
        auto it = std::lower_bound(u_.begin(), u_.end(), d - 1e-9);
        if (it == u_.end() || std::abs(*it - d) > 1e-9) throw std::logic_error("date not in union");
        return (int)(it - u_.begin());
    }
    int find_t(double d) const {
        for (int k = 0; k < (int)t_.size(); ++k) if (std::abs(t_[k] - d) < 1e-9) return k;
        return -1;
    }

    void build() {
        int nT = n_times();
        // per-trade schedules
        std::vector<std::vector<double>> fixed(tr_.size()), flt(tr_.size());
        for (size_t i = 0; i < tr_.size(); ++i) {
            const auto& tr = tr_[i];
            int nf = (int)std::lround((tr.maturity - tr.start) * tr.fixed_freq);
            int nl = (int)std::lround((tr.maturity - tr.start) * tr.float_freq);
            for (int j = 1; j <= nf; ++j) fixed[i].push_back(tr.start + (double)j / tr.fixed_freq);
            for (int j = 1; j <= nl; ++j) flt[i].push_back(tr.start + (double)j / tr.float_freq);
            for (double d : fixed[i]) u_.push_back(d);
            for (double d : flt[i]) u_.push_back(d);
            u_.push_back(tr.start);
        }
        std::sort(u_.begin(), u_.end());
        std::vector<double> uniq;
        for (double d : u_) if (uniq.empty() || d - uniq.back() > 1e-9) uniq.push_back(d);
        u_ = uniq;
        int nU = (int)u_.size();

        first_u_.resize(nT);
        lnA_.assign((size_t)nT * nU, 0.0);
        B_.assign((size_t)nT * nU, 0.0);
        for (int k = 0; k < nT; ++k) {
            first_u_[k] = (int)(std::upper_bound(u_.begin(), u_.end(), t_[k] + 1e-9) - u_.begin());
            for (int j = 0; j < nU; ++j) {
                if (u_[j] < t_[k] - 1e-9) continue;
                lnA_[(size_t)k * nU + j] = hw_.lnA(t_[k], u_[j]);
                B_[(size_t)k * nU + j] = hw_.B(t_[k], u_[j]);
            }
        }
        // plans
        fixed_u_.resize(tr_.size());
        mat_u_.resize(tr_.size()); start_u_.resize(tr_.size());
        plan_.assign(tr_.size() * nT, Step{});
        for (size_t i = 0; i < tr_.size(); ++i) {
            const auto& tr = tr_[i];
            for (double d : fixed[i]) fixed_u_[i].push_back(find_u(d));
            mat_u_[i] = find_u(tr.maturity);
            start_u_[i] = find_u(tr.start);
            std::vector<double> resets{tr.start};
            for (size_t j = 0; j + 1 < flt[i].size(); ++j) resets.push_back(flt[i][j]);
            for (int k = 0; k < nT; ++k) {
                double t = t_[k];
                Step& st = plan_[i * nT + k];
                if (t >= tr.maturity - EPS) continue;
                st.alive = true;
                st.fixed_first = (int)(std::upper_bound(fixed[i].begin(), fixed[i].end(), t + EPS) - fixed[i].begin());
                if (t < tr.start - EPS) { st.forward = true; continue; }
                int ip = (int)(std::upper_bound(flt[i].begin(), flt[i].end(), t + EPS) - flt[i].begin());
                double reset = resets[ip];
                if (std::abs(t - reset) < EPS) { st.at_reset = true; continue; }
                st.pay_u = find_u(flt[i][ip]);
                st.reset_k = find_t(reset);
                if (st.reset_k < 0) throw std::invalid_argument("float reset date not on the simulation grid");
            }
        }
        // simulation steps
        step_.assign(nT, SimStep{});
        lnD0_.assign(nT, 0.0);
        double a = hw_.a, s = hw_.sigma;
        for (int k = 1; k < nT; ++k) {
            double dt = t_[k] - t_[k - 1], e = std::exp(-a * dt);
            double vx = s * s / (2 * a) * (1 - e * e);
            double vi = s * s / (a * a) * (dt - 2 * (1 - e) / a + (1 - e * e) / (2 * a));
            double cxi = s * s / (2 * a * a) * (1 - e) * (1 - e);
            double l11 = std::sqrt(vx), l21 = cxi / l11;
            step_[k - 1 + 1] = SimStep{e, l11, l21, std::sqrt(std::max(vi - l21 * l21, 0.0)), (1 - e) / a};
        }
        for (int k = 0; k < nT; ++k) lnD0_[k] = hw_.curve.lnP(t_[k]) - 0.5 * hw_.V(0.0, t_[k]);
    }
};

}  // namespace cva
