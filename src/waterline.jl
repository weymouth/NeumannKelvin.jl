arrives(p) = onwaterline(p) && p.n[1]>0
green(d::Kelvin{true}) = (x,p)->∫G(x,p)-∫G(x .* SA[1,1,-1],p)+∫kelvin(x,p,d.ℓ,1,!arrives(p))
setup(table::Table,::Kelvin{true}) = Table(table; q=zeros_like(table.dA), q₀=zeros_like(table.dA))
Φ₀(x,b,d) = sum(p->arrives(p) ? p.q₀*sum(m->∫kelvin(x .* m,p,d.ℓ,0,1),d.mirrors) : zero(eltype(x)),b)
Φ(x,sys::PanelSystem{<:Tuple,<:Kelvin{true}}) = sum(b->Φ_boundary(x,b,sys.domain)+Φ₀(x,b,sys.domain),sys.boundaries)

"""
    rhs(sys::PanelSystem{<:Tuple,<:Kelvin{true}})

Solve the double-body flow for `q₀` and move the arriving waterline to the right-hand side.
"""
function rhs(sys::PanelSystem{<:Tuple,<:Kelvin{true}})
    db = PanelSystem(sys.boundaries;domain=Unbounded((sys.domain.mirrors...,map(m->m .* SA[1,1,-1],sys.domain.mirrors)...)),U=sys.U)
    directsolve!(db,verbose=false); map((b,b₀)->b.q₀ .= b₀.q,sys.boundaries,db.boundaries)
    set_q!(sys,zero(get_q(sys))); r = rhs(db)
    map(sys.boundaries,slices(sys)) do b,I; rᵢ = view(r,I)
        AK.foreachindex(i->rᵢ[i] -= condition(b,i,x->sum(b->Φ₀(x,b,sys.domain),sys.boundaries)),rᵢ)
    end; r
end

"""
    ∫kelvin(x,p,ℓ,q,c)

Integrate `kelvin` over a panel of strength `q` and its waterline of strength `-c*ℓn₁²`.
"""
function ∫kelvin(x,p,ℓ,q,c)
    X,v,x₀ = x/ℓ,map(a->Float64.(a)/ℓ,p.verts),primal(x[1])/ℓ
    r,d = primal.(image(X,p.x/ℓ)),norm(v[3]-v[1])
    behind,deep = all(a->a[1]≤x₀,v),r[3]<-3d
    onwaterline(p) || norm(r)≤4d || !(behind || deep) || return p.dA/ℓ*q*kelvin(X,p.x/ℓ)
    N = ∫nearfield(X,v,q*p.dA/ℓ^2,c*map(waterline,v,next(v)))
    behind ? ℓ*N : ℓ*(N+∫wavelike(X,all(a->a[1]>x₀,v) ? v : clip(v,x₀),p.n,q,c))
end
image(x,a) = SA[x[1]-a[1],x[2]-a[2],x[3]+a[3]]
next(v::SVector{N}) where N = SVector(ntuple(i->v[i%N+1],Val(N)))
prev(v::SVector{N}) where N = SVector(ntuple(i->v[mod1(i-1,N)],Val(N)))
waterline(a,b) = min(a[3],b[3])≥-1e-3 && a≠b ? (b-a)[2]^2/norm(b-a) : 0.
function clip(v,x₀)
    ahead(a) = a[1]>x₀
    crossing(leaving) = reduce(+,map((a,b)->ahead(a)≠ahead(b) && ahead(a)==leaving ? a+(x₀-a[1])/(b[1]-a[1])*(b-a) : zero(a),v,next(v)))
    exit,entry = crossing(true),crossing(false)
    reduce(vcat,map((a,b)->SA[ahead(a) ? a : exit,ahead(b) ? (ahead(a) ? a : entry) : exit],v,next(v)))
end

const x₄,w₄ = ((x,w) = gausslegendre(4); (SVector{4}(1 .+x)/2,SVector{4}(w)/2))
function ∫nearfield(X,v,dA,dλ)
    line(a,b) = sum(w₄.*map(s->nearfield(image(X,a+s*(b-a))...),x₄))
    panel = sum(w₄.*map(s->line(v[1]+s*(v[2]-v[1]),v[end]+s*(v[3]-v[end])),x₄))
    dA*panel-sum(map((a,b,λ)->iszero(λ) ? zero(X[1]) : λ*line(a,b),v,next(v),dλ))
end

function ∫wavelike(X,v,n,q,c)
    r,e,λ = map(a->image(X,a),v),next(v)-v,c*map(waterline,v,next(v))
    z = min(maximum(r->primal(r[3]),r),-1e-15)
    z ≤ -10 && return zero(X[1])
    steep = e[argmax(map(e->abs(e[3]),e))]; τ = steep-(steep⋅n)*n
    reduce(+,map(r,next(r),e,λ) do r₁,r₂,e,λ
        dA = q*(τ⋅(e×n))
        iszero(λ) && abs(dA)<1e-12 ? zero(X[1]) : ∫edge(r₁,r₂,e,t->dA/K(t,τ)-λ,√(-10/z-1))
    end)
end
K(t,a) = -im*kₓ(t)*(a[1]+a[2]*t)+(1+t^2)*a[3]

function ∫edge(r₁,r₂,e,strength,R)
    G(r,t) = g(r[1],r[2],t)-im*r[3]*(1+t^2)
    dG(r,t) = dg(r[1],r[2],t)-2im*r[3]*t
    amplitude(t) = strength(t)/K(t,e)
    wave(r,t) = imag(amplitude(t)*exp(im*G(r,t)))
    both(t) = imag(strength(t)*average_exp(im*G(r₁,t),K(t,e)))

    ranges(r) = finite_ranges(critical(r,-e[1]/e[2],R),t->g(r[1],r[2],t),5.4,R)
    tails(r,rngs) = sum(((i,(t,∞)),)->∞ ? (-1)^i*nsp(t,t->G(r,t),t->dG(r,t),amplitude) : zero(r[1]),enumerate(rngs))
    rngs₁,rngs₂ = ranges(primal.(r₁)),ranges(primal.(r₂))
    cuts = sort(SVector(first.((rngs₁...,rngs₂...))))
    line = sum(1:11) do i
        a,b = cuts[i],cuts[i+1]; on₁,on₂ = covers(rngs₁,(a+b)/2),covers(rngs₂,(a+b)/2)
        a<b && (on₁ || on₂) || return zero(r₁[1])
        f(t) = on₁ && on₂ ? both(t) : on₂ ? wave(r₂,t) : -wave(r₁,t)
        u,du = asinh(a),asinh(b)-asinh(a); m = 1+floor(Int,du/2)
        sum(i->quadgl0(u->f(sinh(u))*cosh(u),u+(i-1)*du/m,u+i*du/m),1:m)
    end
    4(line+tails(r₂,rngs₂)-tails(r₁,rngs₁))
end
covers(rngs,t) = any(i->rngs[i][1]<t<rngs[i+1][1],1:2:5)
function critical((x,y,_),pole,R)
    far = (√max(0,x^2-8y^2)-x)/4y
    near = y==0 ? y : clamp(x^2>8y^2 ? 1/2far : far,-R,R)
    Tuple(sort(map(t->abs(t)<R ? t : near,SA[near,far,pole])))
end
average_exp(a,d) = abs2(d)<1e-2 ? exp(a+d/2)*(1+d^2/24+d^4/1920) : (exp(a+d)-exp(a))/d
