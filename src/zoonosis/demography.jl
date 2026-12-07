"""
    ModelFGY(params::ZoonosisParams; modelname::String="zoonosis") -> ModelFGY

Construct a `Coalescent.jl` `ModelFGY` for the two-host zoonosis model (Models 1, 2, or 3),
where `demes = ["Y1", "Y2"]` and `nondemes = ["X1", "X2"]`.
"""
function ModelFGY(p::ZoonosisParams; modelname::String="zoonosis", t0::Real=0.0, tfin::Real=p.t_peak)
    brxns = [
        CoalescentReaction("Y1", "Y1", RXN_BIRTH, :(beta * X1 * Y1);
            rate_fn = (u, par, t) -> par[:beta] * max(u[3], 0.0) * max(u[1], 0.0)),
        CoalescentReaction("Y1", "Y2", RXN_BIRTH, :(epsilon * beta * X2 * Y1);
            rate_fn = (u, par, t) -> par[:epsilon] * par[:beta] * max(u[4], 0.0) * max(u[1], 0.0)),
        CoalescentReaction("Y2", "Y2", RXN_BIRTH, :(phi * beta * X2 * Y2);
            rate_fn = (u, par, t) -> par[:phi] * par[:beta] * max(u[4], 0.0) * max(u[2], 0.0)),
        CoalescentReaction("Y2", "Y1", RXN_BIRTH, :(psi * beta * X1 * Y2);
            rate_fn = (u, par, t) -> par[:psi] * par[:beta] * max(u[3], 0.0) * max(u[2], 0.0))
    ]
    migrxns = CoalescentReaction[]
    deathrxns = [
        CoalescentReaction("Y1", RXN_DEATH, :((gamma1 + mu1 + m1) * Y1);
            rate_fn = (u, par, t) -> (par[:gamma1] + par[:mu1] + par[:m1]) * max(u[1], 0.0)),
        CoalescentReaction("Y2", RXN_DEATH, :((gamma2 + mu2 + m2) * Y2);
            rate_fn = (u, par, t) -> (par[:gamma2] + par[:mu2] + par[:m2]) * max(u[2], 0.0))
    ]
    nondemerxns = [
        CoalescentReaction("X1", RXN_DYNVAR,
            :(nu1 - beta * X1 * Y1 - psi * beta * X1 * Y2 - mu1 * X1);
            rate_fn = (u, par, t) -> par[:nu1] - par[:beta] * u[3] * u[1] - par[:psi] * par[:beta] * u[3] * u[2] - par[:mu1] * u[3]),
        CoalescentReaction("X2", RXN_DYNVAR,
            :(nu2 - epsilon * beta * X2 * Y1 - phi * beta * X2 * Y2 - mu2 * X2);
            rate_fn = (u, par, t) -> par[:nu2] - par[:epsilon] * par[:beta] * u[4] * u[1] - par[:phi] * par[:beta] * u[4] * u[2] - par[:mu2] * u[4])
    ]
    demes = ["Y1", "Y2"]
    nondemes = ["X1", "X2"]
    initial = Dict(
        "Y1" => p.Y1_0,
        "Y2" => p.Y2_0,
        "X1" => p.X1_0,
        "X2" => p.X2_0
    )
    parameters = Dict(
        "nu1" => p.nu1, "mu1" => p.mu1, "gamma1" => p.gamma1, "m1" => p.m1,
        "beta" => p.beta, "nu2" => p.nu2, "mu2" => p.mu2, "gamma2" => p.gamma2,
        "m2" => p.m2, "epsilon" => p.epsilon, "phi" => p.phi, "psi" => p.psi
    )
    return ModelFGY(;
        modelname=modelname, birthrxn=brxns, migrationrxn=migrxns,
        deathrxn=deathrxns, nondemerxn=nondemerxns, demes=demes, nondemes=nondemes,
        initial=initial, t0=Float64(t0), tfin=Float64(tfin), parameters=parameters
    )
end

"""
    solve_zoonosis_tfgy(base_params::ZoonosisParams; theta=Dict(), x0=nothing, t0=0.0, t1=base_params.t_peak, res=400, solver=Tsit5()) -> TFGY

Solve the two-host SIRS zoonosis forward ODE with consistent `psi` reverse-zoonosis
depletion in `(X1, Y1)` and return a `TFGY{T}` object that supports `ForwardDiff.Dual`
parameters directly (for exact gradients/Hessians through `colik_pik_fgy(..., likelihood=:MASCOT)`).
"""
function solve_zoonosis_tfgy(
    base_params::ZoonosisParams = model1_params();
    theta::AbstractDict = Dict{String,Float64}(),
    x0::Union{Nothing,AbstractDict} = nothing,
    t0::Real = 0.0,
    t1::Real = base_params.t_peak,
    res::Int = 400,
    solver = Tsit5()
)
    getp(name::String, default) = haskey(theta, name) ? theta[name] :
                                  haskey(theta, Symbol(name)) ? theta[Symbol(name)] : default
    nu1    = getp("nu1",    base_params.nu1)
    mu1    = getp("mu1",    base_params.mu1)
    gamma1 = getp("gamma1", base_params.gamma1)
    m1     = getp("m1",     base_params.m1)
    beta   = getp("beta",   base_params.beta)
    nu2    = getp("nu2",    base_params.nu2)
    mu2    = getp("mu2",    base_params.mu2)
    gamma2 = getp("gamma2", base_params.gamma2)
    m2     = getp("m2",     base_params.m2)
    eps    = getp("epsilon", base_params.epsilon)
    phi    = getp("phi",     base_params.phi)
    psi    = getp("psi",     base_params.psi)

    getx(name::String, default) = x0 === nothing ? default :
                                  haskey(x0, name) ? x0[name] :
                                  haskey(x0, Symbol(name)) ? x0[Symbol(name)] : default
    Y1_0 = getx("Y1", base_params.Y1_0)
    Y2_0 = getx("Y2", base_params.Y2_0)
    X1_0 = getx("X1", base_params.X1_0)
    X2_0 = getx("X2", base_params.X2_0)

    T = promote_type(Float64, typeof(nu1), typeof(mu1), typeof(gamma1), typeof(m1),
                     typeof(beta), typeof(nu2), typeof(mu2), typeof(gamma2), typeof(m2),
                     typeof(eps), typeof(phi), typeof(psi),
                     typeof(Y1_0), typeof(Y2_0), typeof(X1_0), typeof(X2_0))

    p_tup = (T(nu1), T(mu1), T(gamma1), T(m1), T(beta),
             T(nu2), T(mu2), T(gamma2), T(m2),
             T(eps), T(phi), T(psi))
    u0 = T[T(Y1_0), T(Y2_0), T(X1_0), T(X2_0)]

    function rhs!(du, u, p, t)
        _nu1, _mu1, _g1, _m1, _b, _nu2, _mu2, _g2, _m2, _eps, _phi, _psi = p
        y1 = max(zero(T), u[1])
        y2 = max(zero(T), u[2])
        x1 = max(zero(T), u[3])
        x2 = max(zero(T), u[4])
        f11 = _b * x1 * y1
        f12 = _eps * _b * x2 * y1
        f22 = _phi * _b * x2 * y2
        f21 = _psi * _b * x1 * y2
        du[1] = f11 + f21 - (_g1 + _mu1 + _m1) * y1
        du[2] = f12 + f22 - (_g2 + _mu2 + _m2) * y2
        du[3] = _nu1 - f11 - f21 - _mu1 * x1
        du[4] = _nu2 - f12 - f22 - _mu2 * x2
        return nothing
    end

    t0_f = Float64(t0)
    t1_f = Float64(t1)
    ts_fwd = collect(range(t0_f, t1_f; length=res))
    prob = ODEProblem(rhs!, u0, (t0_f, t1_f), p_tup)
    sol = solve(prob, solver; saveat=ts_fwd, abstol=1e-9, reltol=1e-7)

    # TFGY is stored in reverse chronological order (times[1] == t1_f, times[end] == t0_f)
    nt = length(ts_fwd)
    times_rev = reverse(ts_fwd)
    Fs = Vector{Matrix{T}}(undef, nt)
    Gs = Vector{Matrix{T}}(undef, nt)
    Ys = Vector{Vector{T}}(undef, nt)
    deaths = Vector{Vector{T}}(undef, nt)
    _b = p_tup[5]; _eps = p_tup[10]; _phi = p_tup[11]; _psi = p_tup[12]
    d1_rate = p_tup[3] + p_tup[2] + p_tup[4]
    d2_rate = p_tup[8] + p_tup[7] + p_tup[9]
    zT = zero(T)

    @inbounds for idx in 1:nt
        u = sol.u[nt - idx + 1]
        y1 = max(zT, u[1])
        y2 = max(zT, u[2])
        x1 = max(zT, u[3])
        x2 = max(zT, u[4])
        F = Matrix{T}(undef, 2, 2)
        F[1, 1] = _b * x1 * y1
        F[1, 2] = _eps * _b * x2 * y1
        F[2, 1] = _psi * _b * x1 * y2
        F[2, 2] = _phi * _b * x2 * y2
        Fs[idx] = F
        Gs[idx] = zeros(T, 2, 2)
        Ys[idx] = T[y1, y2]
        deaths[idx] = T[d1_rate * y1, d2_rate * y2]
    end
    return TFGY{T}(times_rev, Fs, Gs, Ys, deaths, ["Y1", "Y2"])
end

"""
    zoonosis_demographic_process(base_params::ZoonosisParams = model1_params()) -> Function

Return a `phydynR` demographic process function `dm(theta, x0, t0, t1; res=1000)` for the
two-host zoonosis model with consistent forward ODE integration (including reverse-zoonosis
`psi` depletion in `X1, Y1`) and `ForwardDiff.Dual` support.
"""
function zoonosis_demographic_process(base_params::ZoonosisParams = model1_params())
    function dm_zoonosis(
        theta::AbstractDict = Dict{String,Float64}(),
        x0::Union{Nothing,AbstractDict} = nothing,
        t0::Real = 0.0,
        t1::Real = base_params.t_peak;
        res::Int = 1000,
        solver = Tsit5()
    )
        return solve_zoonosis_tfgy(base_params; theta=theta, x0=x0, t0=t0, t1=t1, res=res, solver=solver)
    end
    return dm_zoonosis
end

"""
    ModelFGY(bp::BridgeHostParams; modelname="bridge_host", t0=0.0, tfin=bp.t_peak) -> ModelFGY

Construct a 3-deme `ModelFGY` for the Wildlife (`Y1`) → Bridge/Livestock (`Y2`) → Human (`Y3`)
spillover cascade (`demes = ["Y1", "Y2", "Y3"]`, `nondemes = ["X1", "X2", "X3"]`).
"""
function ModelFGY(bp::BridgeHostParams; modelname::String="bridge_host", t0::Real=0.0, tfin::Real=bp.t_peak)
    brxns = [
        CoalescentReaction("Y1", "Y1", RXN_BIRTH, :(beta1 * X1 * Y1);
            rate_fn = (u, par, t) -> par[:beta1] * max(u[4], 0.0) * max(u[1], 0.0)),
        CoalescentReaction("Y1", "Y2", RXN_BIRTH, :(eps12 * beta1 * X2 * Y1);
            rate_fn = (u, par, t) -> par[:eps12] * par[:beta1] * max(u[5], 0.0) * max(u[1], 0.0)),
        CoalescentReaction("Y1", "Y3", RXN_BIRTH, :(eps13 * beta1 * X3 * Y1);
            rate_fn = (u, par, t) -> par[:eps13] * par[:beta1] * max(u[6], 0.0) * max(u[1], 0.0)),
        CoalescentReaction("Y2", "Y2", RXN_BIRTH, :(phi2 * beta1 * X2 * Y2);
            rate_fn = (u, par, t) -> par[:phi2] * par[:beta1] * max(u[5], 0.0) * max(u[2], 0.0)),
        CoalescentReaction("Y2", "Y3", RXN_BIRTH, :(eps23 * beta1 * X3 * Y2);
            rate_fn = (u, par, t) -> par[:eps23] * par[:beta1] * max(u[6], 0.0) * max(u[2], 0.0)),
        CoalescentReaction("Y2", "Y1", RXN_BIRTH, :(psi21 * beta1 * X1 * Y2);
            rate_fn = (u, par, t) -> par[:psi21] * par[:beta1] * max(u[4], 0.0) * max(u[2], 0.0)),
        CoalescentReaction("Y3", "Y3", RXN_BIRTH, :(phi3 * beta1 * X3 * Y3);
            rate_fn = (u, par, t) -> par[:phi3] * par[:beta1] * max(u[6], 0.0) * max(u[3], 0.0)),
        CoalescentReaction("Y3", "Y2", RXN_BIRTH, :(psi32 * beta1 * X2 * Y3);
            rate_fn = (u, par, t) -> par[:psi32] * par[:beta1] * max(u[5], 0.0) * max(u[3], 0.0)),
    ]
    migrxns = CoalescentReaction[]
    deathrxns = [
        CoalescentReaction("Y1", RXN_DEATH, :((gamma1 + mu1 + m1) * Y1);
            rate_fn = (u, par, t) -> (par[:gamma1] + par[:mu1] + par[:m1]) * max(u[1], 0.0)),
        CoalescentReaction("Y2", RXN_DEATH, :((gamma2 + mu2 + m2) * Y2);
            rate_fn = (u, par, t) -> (par[:gamma2] + par[:mu2] + par[:m2]) * max(u[2], 0.0)),
        CoalescentReaction("Y3", RXN_DEATH, :((gamma3 + mu3 + m3) * Y3);
            rate_fn = (u, par, t) -> (par[:gamma3] + par[:mu3] + par[:m3]) * max(u[3], 0.0)),
    ]
    nondemerxns = [
        CoalescentReaction("X1", RXN_DYNVAR, :(nu1 - beta1 * X1 * Y1 - psi21 * beta1 * X1 * Y2 - mu1 * X1);
            rate_fn = (u, par, t) -> par[:nu1] - par[:beta1] * u[4] * u[1] - par[:psi21] * par[:beta1] * u[4] * u[2] - par[:mu1] * u[4]),
        CoalescentReaction("X2", RXN_DYNVAR, :(nu2 - eps12 * beta1 * X2 * Y1 - phi2 * beta1 * X2 * Y2 - psi32 * beta1 * X2 * Y3 - mu2 * X2);
            rate_fn = (u, par, t) -> par[:nu2] - par[:eps12] * par[:beta1] * u[5] * u[1] - par[:phi2] * par[:beta1] * u[5] * u[2] - par[:psi32] * par[:beta1] * u[5] * u[3] - par[:mu2] * u[5]),
        CoalescentReaction("X3", RXN_DYNVAR, :(nu3 - eps13 * beta1 * X3 * Y1 - eps23 * beta1 * X3 * Y2 - phi3 * beta1 * X3 * Y3 - mu3 * X3);
            rate_fn = (u, par, t) -> par[:nu3] - par[:eps13] * par[:beta1] * u[6] * u[1] - par[:eps23] * par[:beta1] * u[6] * u[2] - par[:phi3] * par[:beta1] * u[6] * u[3] - par[:mu3] * u[6]),
    ]
    return ModelFGY(;
        modelname = modelname, birthrxn = brxns, migrationrxn = migrxns,
        deathrxn = deathrxns, nondemerxn = nondemerxns,
        demes = ["Y1", "Y2", "Y3"], nondemes = ["X1", "X2", "X3"],
        initial = Dict("Y1" => bp.Y1_0, "Y2" => bp.Y2_0, "Y3" => bp.Y3_0,
                       "X1" => bp.X1_0, "X2" => bp.X2_0, "X3" => bp.X3_0),
        t0 = Float64(t0), tfin = Float64(tfin),
        parameters = Dict(
            "nu1" => bp.nu1, "mu1" => bp.mu1, "gamma1" => bp.gamma1, "m1" => bp.m1, "beta1" => bp.beta1,
            "nu2" => bp.nu2, "mu2" => bp.mu2, "gamma2" => bp.gamma2, "m2" => bp.m2,
            "nu3" => bp.nu3, "mu3" => bp.mu3, "gamma3" => bp.gamma3, "m3" => bp.m3,
            "eps12" => bp.eps12, "phi2" => bp.phi2, "eps23" => bp.eps23, "eps13" => bp.eps13,
            "phi3" => bp.phi3, "psi21" => bp.psi21, "psi32" => bp.psi32
        )
    )
end

"""
    solve_bridge_host_tfgy(bp::BridgeHostParams; theta=Dict(), x0=nothing, t0=0.0, t1=bp.t_peak, res=400, solver=Tsit5()) -> TFGY

Solve the 3-host Wildlife → Bridge/Livestock → Human ODE and return a `ForwardDiff.Dual`-compatible `TFGY{T}`.
"""
function solve_bridge_host_tfgy(
    bp::BridgeHostParams = bridge_host_params();
    theta::AbstractDict = Dict{String,Float64}(),
    x0::Union{Nothing,AbstractDict} = nothing,
    t0::Real = 0.0,
    t1::Real = bp.t_peak,
    res::Int = 400,
    solver = Tsit5()
)
    getp(name::String, default) = haskey(theta, name) ? theta[name] :
                                  haskey(theta, Symbol(name)) ? theta[Symbol(name)] : default
    beta1 = getp("beta1", bp.beta1)
    eps12 = getp("eps12", bp.eps12)
    phi2  = getp("phi2",  bp.phi2)
    eps23 = getp("eps23", bp.eps23)
    eps13 = getp("eps13", bp.eps13)
    phi3  = getp("phi3",  bp.phi3)
    psi21 = getp("psi21", bp.psi21)
    psi32 = getp("psi32", bp.psi32)

    getx(name::String, default) = x0 === nothing ? default :
                                  haskey(x0, name) ? x0[name] :
                                  haskey(x0, Symbol(name)) ? x0[Symbol(name)] : default
    u0_raw = (getx("Y1", bp.Y1_0), getx("Y2", bp.Y2_0), getx("Y3", bp.Y3_0),
              getx("X1", bp.X1_0), getx("X2", bp.X2_0), getx("X3", bp.X3_0))
    T = promote_type(Float64, typeof(beta1), typeof(eps12), typeof(phi2), typeof(eps23),
                     typeof(eps13), typeof(phi3), typeof(psi21), typeof(psi32),
                     typeof.(u0_raw)...)

    u0 = T[T(v) for v in u0_raw]
    p_tup = (T(bp.nu1), T(bp.mu1), T(bp.gamma1 + bp.mu1 + bp.m1), T(beta1),
             T(bp.nu2), T(bp.mu2), T(bp.gamma2 + bp.mu2 + bp.m2),
             T(bp.nu3), T(bp.mu3), T(bp.gamma3 + bp.mu3 + bp.m3),
             T(eps12), T(phi2), T(eps23), T(eps13), T(phi3), T(psi21), T(psi32))

    function rhs!(du, u, p, t)
        _nu1, _mu1, _d1, _b, _nu2, _mu2, _d2, _nu3, _mu3, _d3, _e12, _p2, _e23, _e13, _p3, _s21, _s32 = p
        y1 = max(zero(T), u[1]); y2 = max(zero(T), u[2]); y3 = max(zero(T), u[3])
        x1 = max(zero(T), u[4]); x2 = max(zero(T), u[5]); x3 = max(zero(T), u[6])
        f11 = _b * x1 * y1
        f12 = _e12 * _b * x2 * y1
        f13 = _e13 * _b * x3 * y1
        f22 = _p2  * _b * x2 * y2
        f23 = _e23 * _b * x3 * y2
        f21 = _s21 * _b * x1 * y2
        f33 = _p3  * _b * x3 * y3
        f32 = _s32 * _b * x2 * y3
        du[1] = f11 + f21 - _d1 * y1
        du[2] = f12 + f22 + f32 - _d2 * y2
        du[3] = f13 + f23 + f33 - _d3 * y3
        du[4] = _nu1 - f11 - f21 - _mu1 * x1
        du[5] = _nu2 - f12 - f22 - f32 - _mu2 * x2
        du[6] = _nu3 - f13 - f23 - f33 - _mu3 * x3
        return nothing
    end

    t0_f = Float64(t0); t1_f = Float64(t1)
    ts_fwd = collect(range(t0_f, t1_f; length=res))
    sol = solve(ODEProblem(rhs!, u0, (t0_f, t1_f), p_tup), solver; saveat=ts_fwd, abstol=1e-9, reltol=1e-7)

    nt = length(ts_fwd)
    times_rev = reverse(ts_fwd)
    Fs = Vector{Matrix{T}}(undef, nt)
    Gs = Vector{Matrix{T}}(undef, nt)
    Ys = Vector{Vector{T}}(undef, nt)
    deaths = Vector{Vector{T}}(undef, nt)
    _b = p_tup[4]; _d1 = p_tup[3]; _d2 = p_tup[7]; _d3 = p_tup[10]
    _e12 = p_tup[11]; _p2 = p_tup[12]; _e23 = p_tup[13]; _e13 = p_tup[14]
    _p3 = p_tup[15]; _s21 = p_tup[16]; _s32 = p_tup[17]
    zT = zero(T)

    @inbounds for idx in 1:nt
        u = sol.u[nt - idx + 1]
        y1 = max(zT, u[1]); y2 = max(zT, u[2]); y3 = max(zT, u[3])
        x1 = max(zT, u[4]); x2 = max(zT, u[5]); x3 = max(zT, u[6])
        F = zeros(T, 3, 3)
        F[1, 1] = _b * x1 * y1
        F[1, 2] = _e12 * _b * x2 * y1
        F[1, 3] = _e13 * _b * x3 * y1
        F[2, 1] = _s21 * _b * x1 * y2
        F[2, 2] = _p2  * _b * x2 * y2
        F[2, 3] = _e23 * _b * x3 * y2
        F[3, 2] = _s32 * _b * x2 * y3
        F[3, 3] = _p3  * _b * x3 * y3
        Fs[idx] = F
        Gs[idx] = zeros(T, 3, 3)
        Ys[idx] = T[y1, y2, y3]
        deaths[idx] = T[_d1 * y1, _d2 * y2, _d3 * y3]
    end
    return TFGY{T}(times_rev, Fs, Gs, Ys, deaths, ["Y1", "Y2", "Y3"])
end

function bridge_host_demographic_process(bp::BridgeHostParams = bridge_host_params())
    function dm_bridge(
        theta::AbstractDict = Dict{String,Float64}(),
        x0::Union{Nothing,AbstractDict} = nothing,
        t0::Real = 0.0,
        t1::Real = bp.t_peak;
        res::Int = 500,
        solver = Tsit5()
    )
        return solve_bridge_host_tfgy(bp; theta=theta, x0=x0, t0=t0, t1=t1, res=res, solver=solver)
    end
    return dm_bridge
end
