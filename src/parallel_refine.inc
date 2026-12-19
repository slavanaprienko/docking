// Included in the private namespace of search.cpp on qualified Apple ARM64 builds.
constexpr std::size_t trial_capacity = 24; // Six rigid parameters and up to eighteen torsions.

struct TrialView {
    const Conformer* shape;
    Transform start;
    const float* x;
    float* gradient;
    float incumbent;
};

// The lanes share one ligand and one geometry. Every lane carries its own
// rotation, torsions, trial parameters, incumbent and output derivatives.
struct FourObjectives {
    using P = SeedSampler::Points;
    using Q = SeedSampler::Rotation;
    using Four = SeedSampler::Four;
    static P broadcast(Vec a) {
        return {vdupq_n_f32(a.x), vdupq_n_f32(a.y), vdupq_n_f32(a.z)};
    }
    static Vec lane(P p, unsigned k) { return {p.x[k], p.y[k], p.z[k]}; }
    static P sub(P a, P b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
    static P cross4(P a, P b) { return SeedSampler::cross(a, b); }
    static Four dot4(P a, P b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
    static Q product(Q a, Q b) {
        return {a.w*b.w - dot4(a.v, b.v), b.v*a.w + a.v*b.w + cross4(a.v, b.v)};
    }
    struct Frame {
        Q rotation;
        P origin;
        P operator()(Vec p) const { return origin + rotation.rotate(p); }
    };
    struct Load { P force, torque; };
    const Grid& grid;
    const Ligand& ligand;
    const Vector& scale;
    std::vector<Frame> frames;
    std::vector<P> points, gradients;
    std::vector<Load> groups;
    std::vector<Four> angles, angular;

    FourObjectives(const Grid& grid, const Ligand& ligand, const Vector& scale)
        : grid(grid), ligand(ligand), scale(scale), frames(ligand.torsions.size() + 1),
          points(ligand.atoms.size()), gradients(ligand.atoms.size()), groups(frames.size()),
          angles(ligand.torsions.size()), angular(angles.size()) {}

    Four evaluate(const std::array<TrialView, 4>& jobs) {
        Q q{};
        P center{};
        std::array<Vec, 4> rotations;
        Four incumbents{};
        for (unsigned k = 0; k < 4; ++k) {
            const auto& job = jobs[k];
            const auto* x = job.x;
            rotations[k] = Vec{x[3], x[4], x[5]} * scale[3];
            const auto r = Quaternion::rotation_vector(rotations[k]) * job.start.rotation;
            const auto o = job.start.origin + Vec{x[0], x[1], x[2]};
            q.w[k] = r.w; q.v.x[k] = r.v.x; q.v.y[k] = r.v.y; q.v.z[k] = r.v.z;
            center.x[k] = o.x; center.y[k] = o.y; center.z[k] = o.z;
            incumbents[k] = std::isfinite(job.incumbent)
                ? job.incumbent : std::numeric_limits<float>::infinity();
        }
        frames[0] = {q, {}};
        for (unsigned j = 0; j < angles.size(); ++j) {
            const auto& t = ligand.torsions[j];
            const auto& parent = frames[t.parent_group];
            Four sine{}, cosine{};
            for (unsigned k = 0; k < 4; ++k) {
                const auto& job = jobs[k];
                const float angle = job.shape->angles[j] + scale[6 + j] * job.x[6 + j];
                angles[j][k] = angle;
                sine[k] = std::sin(angle * .5f);
                cosine[k] = std::cos(angle * .5f);
            }
            const Q child = product(parent.rotation, Q{cosine, broadcast(t.axis) * sine});
            frames[j + 1] = {child, sub(parent(t.pivot), child.rotate(t.pivot))};
        }
        P mean{};
        const auto reciprocal = vdupq_n_f32(1.0f / ligand.heavy_atoms.size());
        for (const auto i : ligand.heavy_atoms) {
            const auto& atom = ligand.atoms[i];
            points[i] = frames[atom.group](atom.position);
            mean = mean + points[i];
        }
        const auto offset = sub(center, mean * reciprocal);
        Four score{};
        P total{};
        for (const auto i : ligand.heavy_atoms) {
            const auto t = ligand.atoms[i].type;
            P gradient;
            score += SeedSampler::sample<true>(grid, {t, t, t, t}, points[i] + offset, &gradient);
            gradients[i] = gradient;
            total = total + gradient;
        }
        if (vminvq_u32(vcgeq_f32(score, incumbents))) return score;
        Four strain{};
        const auto weights = grid.strain_weights();
        const auto repulsion = [&](const ClashPair& pair, float radius_scale, float weight) {
            const auto delta = sub(points[pair.first], points[pair.second]);
            const auto squared = dot4(delta, delta);
            const auto clear = vcgeq_f32(squared, vdupq_n_f32(radius_scale * radius_scale * pair.cutoff_squared));
            if (vminvq_u32(clear)) return;
            const auto distance = vsqrtq_f32(squared + 1e-8f);
            // The original scalar overlap contracts the product and subtraction.
            const auto overlap = vfmaq_f32(-distance, vdupq_n_f32(radius_scale), vdupq_n_f32(pair.radius_sum));
            strain = vbslq_f32(clear, strain, strain + (5 * weight) * overlap * overlap);
            const auto g = delta * ((-10 * weight) * overlap / distance);
            const auto masked = [&](P a, P b) {
                return P{vbslq_f32(clear, a.x, b.x), vbslq_f32(clear, a.y, b.y), vbslq_f32(clear, a.z, b.z)};
            };
            auto& a = gradients[pair.first];
            auto& b = gradients[pair.second];
            a = masked(a, a + g);
            b = masked(b, sub(b, g));
        };
        for (const auto& pair : ligand.clash_pairs) repulsion(pair, contact, weights.nonbonded);
        if (weights.one_four > 0) {
            for (const auto& pair : ligand.one_four_pairs) repulsion(pair, one_four_contact, weights.one_four);
        }
        const float height = 0.1f * weights.torsion;
        for (unsigned i = 0; i < angles.size(); ++i) {
            const auto& t = ligand.torsions[i];
            const auto phase = float(t.periodicity) * (angles[i] - t.preference);
            Four sine{}, cosine{};
            for (unsigned k = 0; k < 4; ++k) {
                sine[k] = std::sin(phase[k]);
                cosine[k] = std::cos(phase[k]);
            }
            strain += height * (1 - cosine);
            angular[i] = height * t.periodicity * sine;
        }
        score = vbslq_f32(vcgeq_f32(score, incumbents), score, score + strain);
        if (vminvq_u32(vcgeq_f32(score, incumbents))) return score;
        mean = total * reciprocal;
        std::fill(groups.begin(), groups.end(), Load{});
        for (const auto i : ligand.heavy_atoms) {
            auto& w = groups[ligand.atoms[i].group];
            const auto f = sub(gradients[i], mean);
            w.force = w.force + f;
            w.torque = w.torque + cross4(points[i], f);
        }
        for (unsigned group = static_cast<unsigned>(angles.size()); group > 0; --group) {
            const auto& t = ligand.torsions[group - 1];
            const auto& parent = frames[t.parent_group];
            const auto& w = groups[group];
            const auto moment = sub(w.torque, cross4(parent(t.pivot), w.force));
            angular[group - 1] += dot4(parent.rotation.rotate(t.axis), moment);
            auto& previous = groups[t.parent_group];
            previous.force = previous.force + w.force;
            previous.torque = previous.torque + w.torque;
        }
        for (unsigned k = 0; k < 4; ++k) {
            auto* g = jobs[k].gradient;
            const Vec r = rotation_gradient(rotations[k], lane(groups[0].torque, k));
            g[0] = total.x[k]; g[1] = total.y[k]; g[2] = total.z[k];
            g[3] = r.x * scale[3]; g[4] = r.y * scale[4]; g[5] = r.z * scale[5];
            for (unsigned i = 0; i < angular.size(); ++i) g[6 + i] = angular[i][k] * scale[6 + i];
        }
        return score;
    }
};

// Apple Clang 21 Release on the M2 computes each history
// dot product with separately rounded products in complete groups of four,
// then fused multiplies and adds for the remaining scalar elements.
// Preserve that ordering while keeping a short direction in registers.
template<unsigned N>
void compact_direction(Refinement& state) {
    std::array<float, N> d;
    std::copy_n(state.g.begin(), N, d.begin());
    const auto product = [&](std::span<const float> h) {
#pragma clang fp contract(off)
        float sum = 0;
        constexpr unsigned full = N / 4 * 4;
        for (unsigned i = 0; i < full; i += 4) {
            const auto terms = vld1q_f32(h.data() + i) * vld1q_f32(d.data() + i);
            for (unsigned j = 0; j < 4; ++j) sum += terms[j];
        }
        for (unsigned i = full; i < N; ++i) sum = std::fma(h[i], d[i], sum);
        return sum;
    };
    const auto used = std::min(state.stored, memory);
    for (unsigned j = 0; j < used; ++j) {
        auto& h = state.history[(state.stored - 1 - j) % memory];
        h.alpha = h.rho * product(h.s);
        for (unsigned i = 0; i < N; ++i) d[i] -= h.alpha * h.y[i];
    }
    for (auto& v : d) v *= state.gamma;
    for (unsigned j = used; j > 0; --j) {
        const auto& h = state.history[(state.stored - j) % memory];
        const float beta = h.rho * product(h.y);
        for (unsigned i = 0; i < N; ++i) d[i] += h.s[i] * (h.alpha - beta);
    }
    std::copy_n(d.begin(), N, state.direction.begin());
}

void make_direction(Refinement& state) {
    switch (state.direction.size()) {
    case 6: return compact_direction<6>(state);
    case 7: return compact_direction<7>(state);
    case 8: return compact_direction<8>(state);
    case 9: return compact_direction<9>(state);
    case 10: return compact_direction<10>(state);
    case 11: return compact_direction<11>(state);
    case 12: return compact_direction<12>(state);
    case 13: return compact_direction<13>(state);
    case 14: return compact_direction<14>(state);
    case 15: return compact_direction<15>(state);
    case 16: return compact_direction<16>(state);
    case 17: return compact_direction<17>(state);
    case 18: return compact_direction<18>(state);
    case 19: return compact_direction<19>(state);
    case 20: return compact_direction<20>(state);
    case 21: return compact_direction<21>(state);
    case 22: return compact_direction<22>(state);
    case 23: return compact_direction<23>(state);
    case 24: return compact_direction<24>(state);
    default: throw std::logic_error("invalid short-vector dimension");
    }
}

// A lane owns the same history as an ordinary single-start refinement.
// request() and consume() stop at each independent objective call. They
// never move another lane's line search forward to keep the group aligned.
struct Lane {
    std::optional<Refinement> solver;
    std::array<float, state_vectors * trial_capacity> workspace;
    unsigned job, remaining, attempt;
    float slope, step;
    TrialView view;

    bool request(const Vector& scale) {
        auto& state = *solver;
        if (!remaining) return false;
        if (inner(state.g, state.g) < 1e-8f) return false;
        make_direction(state);
        slope = inner(state.g, state.direction);
        if (!(slope > 0)) return false;
        const auto d = state.direction;
        float limit = std::max(1.0f, length({d[0], d[1], d[2]}));
        for (unsigned i = 3; i < d.size(); ++i)
            limit = std::max(limit, 2 * std::abs(scale[i] * d[i]));
        step = 1 / limit;
        attempt = 0;
        --remaining;
        prepare();
        return true;
    }

    void prepare() {
        auto& state = *solver;
        for (unsigned i = 0; i < state.x.size(); ++i)
            state.trial[i] = state.x[i] - step * state.direction[i];
        view.x = state.trial.data();
        view.gradient = state.next.data();
        view.incumbent = state.score;
    }

    bool consume(const Vector& scale, float value) {
        auto& state = *solver;
        if (!(value < state.score && value <= state.score - 1e-4f * step * slope)) {
            if (++attempt == 9) return false;
            step *= 0.5f;
            prepare();
            return true;
        }
        const auto n = state.x.size();
        float sy = 0, yy = 0;
        for (unsigned i = 0; i < n; ++i) {
            const float y = state.next[i] - state.g[i];
            sy += (state.trial[i] - state.x[i]) * y;
            yy += y * y;
        }
        if (sy > 1e-8f && yy > 1e-8f) {
            auto& h = state.history[state.stored++ % memory];
            h.rho = 1 / sy;
            state.gamma = std::clamp(sy / yy, 1e-5f, 1.0f);
            for (unsigned i = 0; i < n; ++i) {
                h.s[i] = state.trial[i] - state.x[i];
                h.y[i] = state.next[i] - state.g[i];
            }
        }
        state.score = value;
        std::swap(state.x, state.trial);
        std::swap(state.g, state.next);
        return request(scale);
    }
};

void refine_group(const Grid& grid, const Ligand& ligand, const Vector& scale,
                  const std::vector<Conformer>& shapes, const std::vector<Seed>& starts,
                  std::span<const unsigned> order, std::span<const ClashBlock> blocks,
                  std::vector<Result>& out, unsigned steps, std::span<float> retained = {}) {
    if (!retained.empty() && retained.size() != starts.size() * scale.size())
        throw std::logic_error("Unexpected restart parameter count");
    const auto save = [&](unsigned job, const Refinement& state) {
        if (!retained.empty()) std::ranges::copy(state.x, retained.begin() + job * scale.size());
    };
    FourObjectives objectives(grid, ligand, scale);
    std::array<Lane, 4> lanes;
    std::array<TrialView, 4> views;
    unsigned next = 0, running = 0;
    auto objective_for = [&](unsigned i) {
        const auto& seed = starts[i];
        return Objective(grid, ligand, shapes[seed.conformer], scale, seed.pose, blocks);
    };
    auto fill = [&](unsigned k) {
        auto& lane = lanes[k];
        while (next < order.size()) {
            lane.job = order[next++];
            const auto& seed = starts[lane.job];
            lane.view = {&shapes[seed.conformer], seed.pose, nullptr, nullptr, 0};
            auto objective = objective_for(lane.job);
            auto& state = lane.solver.emplace(objective, lane.workspace, scale.size());
            lane.remaining = steps;
            if (lane.request(scale)) {
                views[k] = lane.view;
                ++running;
                return;
            }
            save(lane.job, state);
            out[lane.job] = objective.finish(state.x, state.score);
            lane.solver.reset();
        }
    };
    for (unsigned k = 0; k < 4; ++k) fill(k);
    while (running) {
        // At the tail, duplicate one active input in each empty lane. Keep
        // output destinations disjoint and discard these padding results.
        if (running < 4) {
            auto active = std::ranges::find_if(lanes, [](const auto& lane) {
                return lane.solver.has_value();
            });
            for (unsigned k = 0; k < 4; ++k) {
                if (lanes[k].solver) continue;
                views[k] = active->view;
                views[k].gradient = lanes[k].workspace.data();
            }
        }
        const auto values = objectives.evaluate(views);
        for (unsigned k = 0; k < 4; ++k) {
            auto& lane = lanes[k];
            if (!lane.solver) continue;
            if (lane.consume(scale, values[k])) {
                views[k] = lane.view;
                continue;
            }
            const auto& state = *lane.solver;
            save(lane.job, state);
            out[lane.job] = objective_for(lane.job).finish(state.x, state.score);
            lane.solver.reset();
            --running;
            fill(k);
        }
    }
}
