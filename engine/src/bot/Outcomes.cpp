// sts-bot code, not part of Ziegler's fork (see NOTICE.md).

#include "bot/Outcomes.h"

#include <tuple>

#include <algorithm>
#include <numeric>

#include "combat/CardInstance.h"

using namespace sts;
using namespace sts::bot;

namespace {
    // Listing gives up on a run with more random calls than this (a loop that retries until a
    // pick fits, like Mummified Hand's, could otherwise go on).
    constexpr int MAX_LISTED_CALLS = 32;

    constexpr int CARD_KIND = 0;
    constexpr int OTHER_KIND = 1;
    constexpr std::uint64_t KIND_SALT[2] = {0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL};

    // Cards that make the same outcome when drawn or picked: equal in all but their uniqueId.
    bool sameCard(const CardInstance &a, const CardInstance &b) {
        return a.id == b.id && a.specialData == b.specialData && a.cost == b.cost && a.costForTurn == b.costForTurn
               && a.upgraded == b.upgraded && a.freeToPlayOnce == b.freeToPlayOnce && a.retain == b.retain;
    }

    // A canonical order of cards that ignores uniqueId, consistent with sameCard (multiset draws).
    bool cardBefore(const CardInstance &a, const CardInstance &b) {
        const auto key = [](const CardInstance &c) {
            return std::make_tuple(static_cast<int>(c.id), static_cast<int>(c.upgraded), static_cast<int>(c.cost),
                                   static_cast<int>(c.costForTurn), static_cast<long long>(c.specialData),
                                   static_cast<int>(c.freeToPlayOnce), static_cast<int>(c.retain));
        };
        return key(a) < key(b);
    }
}

bool sts::bot::drawOrderMatters(const BattleContext &bc) {
    return bc.player.hasStatus<PS::EVOLVE>() || bc.player.hasStatus<PS::FIRE_BREATHING>();
}

std::uint64_t sts::bot::splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void OutcomeChooser::startListing(int maxRunsAllowed, int maxCallsAllowed) {
    listing = true;
    fail = false;
    maxRuns = maxRunsAllowed;
    maxCalls = maxCallsAllowed;
    runsDone = 0;
    opts.clear();
    path.clear();
    depth = 0;
    branches = 0;
    prob = 1.0;
    fallback = 0x2545f4914f6cdd1dULL;
    zero = false;
    burstOpen = false;
    burstSize = 0;
    burstRuns.clear();
}

bool OutcomeChooser::nextRun() {
    ++runsDone;
    if (fail) {
        return false;
    }
    path.resize(static_cast<std::size_t>(depth));     // a run makes the calls its prefix leads to
    opts.resize(path.empty() ? 0 : static_cast<std::size_t>(path.back().first + path.back().count));
    while (!path.empty() && path.back().chosen + 1 >= path.back().count) {
        opts.resize(static_cast<std::size_t>(path.back().first));
        path.pop_back();
    }
    if (path.empty()) {
        return false;
    }
    if (runsDone >= maxRuns) {
        fail = true;    // more sequences than allowed
        return false;
    }
    ++path.back().chosen;
    depth = 0;
    branches = 0;
    prob = 1.0;
    zero = false;
    burstOpen = false;
    burstSize = 0;
    burstRuns.clear();
    return true;
}

void OutcomeChooser::startSampling(std::uint64_t s, int n) {
    listing = false;
    fail = false;
    seed = s;
    runs = std::max(1, n);
    run = 0;
    depth = 0;
    prob = 1.0;
}

void OutcomeChooser::beginSample(int r) {
    run = r;
    depth = 0;
    branches = 0;
    kindCalls[CARD_KIND] = 0;
    kindCalls[OTHER_KIND] = 0;
}

int OutcomeChooser::pick(int kind) {
    const int count = static_cast<int>(scratch.size());
    if (count <= 1) {
        return count == 1 ? scratch[0].value : 0;
    }
    ++branches;
    if (!listing) {
        // Latin hypercube: the i-th call of this kind in run j takes the quantile (p(j) + offset) / runs.
        const int i = kindCalls[kind]++;
        const std::uint64_t h = splitmix64(seed ^ KIND_SALT[kind] ^ splitmix64(static_cast<std::uint64_t>(i) + 1));
        const double offset = static_cast<double>(h >> 11) * 0x1.0p-53;
        int a = 1 + static_cast<int>((h >> 8) % static_cast<std::uint64_t>(runs));
        while (std::gcd(a, runs) != 1) {
            ++a;
        }
        const int b = static_cast<int>((h >> 40) % static_cast<std::uint64_t>(runs));
        const int p = (a * run + b) % runs;
        const double u = (static_cast<double>(p) + offset) / static_cast<double>(runs);
        double acc = 0.0;
        for (const Option &o : scratch) {
            acc += o.weight;
            if (u < acc) {
                return o.value;
            }
        }
        return scratch.back().value;
    }
    if (!fail && depth >= maxCalls) {
        fail = true;
    }
    if (fail) {
        fallback = splitmix64(fallback);
        return scratch[static_cast<std::size_t>(fallback % static_cast<std::uint64_t>(count))].value;
    }
    Option taken{};
    if (depth < static_cast<int>(path.size())) {
        const Call &c = path[static_cast<std::size_t>(depth)];
        if (c.count != count) {     // not the call the sequence was listed with: give up
            fail = true;
            return scratch[0].value;
        }
        taken = opts[static_cast<std::size_t>(c.first + c.chosen)];
    } else {
        path.push_back(Call{static_cast<int>(opts.size()), count, 0});
        opts.insert(opts.end(), scratch.begin(), scratch.end());
        taken = scratch[0];
    }
    ++depth;
    prob *= taken.weight;
    return taken.value;
}

int OutcomeChooser::choose(int n) {
    closeBurst();
    scratch.clear();
    if (n > 1 && listing && !fail && n > maxRuns) {
        fail = true;    // more outcomes in one call than runs allowed
    }
    const double w = n > 0 ? 1.0 / static_cast<double>(n) : 1.0;
    for (int i = 0; i < n; ++i) {
        scratch.push_back(Option{i, w});
    }
    return pick(OTHER_KIND);
}

int OutcomeChooser::chooseCard(const CardInstance *cards, int n) {
    scratch.clear();
    for (int i = 0; i < n; ++i) {
        bool merged = false;
        for (Option &o : scratch) {
            if (sameCard(cards[o.value], cards[i])) {
                o.weight += 1.0;
                merged = true;
                break;
            }
        }
        if (!merged) {
            scratch.push_back(Option{i, 1.0});
        }
    }
    for (Option &o : scratch) {
        o.weight /= static_cast<double>(n);
    }
    if (listing && !fail && static_cast<int>(scratch.size()) > maxRuns) {
        fail = true;
    }
    if (!listing || !multiset || fail) {
        return pick(CARD_KIND);
    }
    // Multiset draws: a call right after a card call on the same pile, one card fewer, goes on the
    // burst and may only take cards not before the burst's last one.
    const bool goesOn = burstOpen && cards == burstCards && n == burstN - 1;
    if (!goesOn) {
        closeBurst();
    }
    const int anyCard = scratch.empty() ? 0 : scratch[0].value;
    if (goesOn) {
        std::size_t kept = 0;
        for (const Option &o : scratch) {
            if (!cardBefore(cards[o.value], burstLast)) {
                scratch[kept++] = o;
            }
        }
        scratch.resize(kept);
    }
    if (scratch.empty()) {
        zero = true;    // these cards come in another run's order
        return anyCard;
    }
    int value;
    if (scratch.size() == 1) {
        prob *= scratch[0].weight;      // pick() takes a single option without its weight
        value = scratch[0].value;
    } else {
        value = pick(CARD_KIND);
    }
    const CardInstance &c = cards[value];
    if (burstSize > 0 && sameCard(c, burstLast)) {
        ++burstRuns.back();
    } else {
        burstRuns.push_back(1);
    }
    burstLast = c;
    ++burstSize;
    burstCards = cards;
    burstN = n;
    burstOpen = true;
    return value;
}

int OutcomeChooser::chooseWeighted(const double *weights, int n) {
    closeBurst();
    scratch.clear();
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        total += std::max(0.0, weights[i]);
    }
    for (int i = 0; i < n; ++i) {
        if (weights[i] > 0.0) {
            scratch.push_back(Option{i, weights[i] / total});
        }
    }
    if (listing && !fail && static_cast<int>(scratch.size()) > maxRuns) {
        fail = true;
    }
    return pick(OTHER_KIND);
}

double OutcomeChooser::burstOrders() const {
    // m! / prod(r!) for a burst of m cards with r equal cards of each kind.
    double orders = 1.0;
    int m = 0;
    for (const int r : burstRuns) {
        for (int k = 1; k <= r; ++k) {
            ++m;
            orders *= static_cast<double>(m) / static_cast<double>(k);
        }
    }
    return orders;
}

void OutcomeChooser::closeBurst() {
    if (burstOpen) {
        prob *= burstOrders();
    }
    burstOpen = false;
    burstSize = 0;
    burstRuns.clear();
}

double OutcomeChooser::probability() const {
    if (zero) {
        return 0.0;
    }
    return burstOpen ? prob * burstOrders() : prob;
}

bool OutcomeChooser::chooseBool(float chance) {
    closeBurst();
    scratch.clear();
    const double c = static_cast<double>(chance);
    if (c > 0.0) {
        scratch.push_back(Option{1, std::min(1.0, c)});
    }
    if (c < 1.0) {
        scratch.push_back(Option{0, 1.0 - std::max(0.0, c)});
    }
    return pick(OTHER_KIND) != 0;
}

void OutcomeChooser::unlisted() {
    closeBurst();
    ++branches;
    if (listing) {
        fail = true;
    }
}

int sts::bot::makeOutcomes(OutcomeChooser &chooser, const BattleContext &state, const search::Action &action,
                           std::uint64_t seed, bool list, int maxRuns, int samples,
                           std::vector<BattleContext> &states, std::vector<double> &weights, OutcomeKind &kind) {
    samples = std::max(1, samples);
    // The action once on a copy whose rng asks the chooser; -> calls that had more than one outcome.
    auto run = [&](int slot, std::uint64_t rngSeed) {
        if (static_cast<int>(states.size()) <= slot) {
            states.resize(static_cast<std::size_t>(slot) + 1);
        }
        BattleContext &s = states[static_cast<std::size_t>(slot)];
        s = state;
        const Random parentRng = s.rng;
        s.rng = Random(rngSeed);
        s.rng.chooser = &chooser;
        action.execute(s);
        s.rng = parentRng;      // drops the chooser; the rng is no part of a state's identity
        return chooser.branching();
    };
    auto setWeight = [&](int i, double w) {
        if (static_cast<int>(weights.size()) <= i) {
            weights.resize(static_cast<std::size_t>(i) + 1);
        }
        weights[static_cast<std::size_t>(i)] = w;
    };
    // The first sample: most actions have one outcome, and then it is the only one.
    chooser.startSampling(seed, samples);
    chooser.beginSample(0);
    if (run(0, splitmix64(seed ^ 1)) == 0) {
        kind = OutcomeKind::SINGLE;
        setWeight(0, 1.0);
        return 1;
    }
    if (list) {
        // Listed after the first sample's slot, then moved to the front.
        int n = 0;
        chooser.startListing(maxRuns, MAX_LISTED_CALLS);
        do {
            run(1 + n, splitmix64(seed ^ 2));
            if (chooser.failed()) {
                break;
            }
            setWeight(n, chooser.probability());
            ++n;
        } while (chooser.nextRun());
        if (!chooser.failed()) {
            std::rotate(states.begin(), states.begin() + 1, states.begin() + 1 + n);
            kind = OutcomeKind::LISTED;
            return n;
        }
    }
    // Sampled: the first sample and the rest of the Latin hypercube.
    chooser.startSampling(seed, samples);
    for (int j = 1; j < samples; ++j) {
        chooser.beginSample(j);
        run(j, splitmix64(seed ^ (static_cast<std::uint64_t>(j) + 1)));
    }
    for (int j = 0; j < samples; ++j) {
        setWeight(j, 1.0);
    }
    kind = OutcomeKind::SAMPLED;
    return samples;
}
