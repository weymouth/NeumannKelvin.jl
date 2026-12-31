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
    X,x₀,dA = x/ℓ,primal(x[1])/ℓ,q*p.dA/ℓ^2
    dλ = c*map(waterline,p.verts,next(p.verts))/ℓ
    v = map(a->Float64.(a-((a-p.x)⋅p.n)*p.n)/ℓ,p.verts)
    r,d = primal.(image(X,p.x/ℓ)),norm(v[3]-v[1])
    behind,deep = all(a->a[1]≤x₀,v),r[3]<-3d
    iszero(dλ) && norm(r)>4d && (behind || deep) && return ℓ*dA*kelvin(X,p.x/ℓ)
    N = ∫nearfield(X,v,dA,dλ)
    behind ? ℓ*N : ℓ*(N+∫wavelike(X,ahead(x₀,v,dλ,p.n),p.n,q))
end
image(x,a) = SA[x[1]-a[1],x[2]-a[2],x[3]+a[3]]
next(v::SVector{N}) where N = SVector(ntuple(i->v[i%N+1],Val(N)))
waterline(a,b) = min(a[3],b[3])≥-1e-4 ? (b-a)[2]^2/norm(b-a) : 0.

const x₄,w₄ = ((x,w) = gausslegendre(4); (SVector{4}(1 .+x)/2,SVector{4}(w)/2))
function ∫nearfield(X,v,dA,dλ)
    line(a,b) = sum(w₄.*map(s->nearfield(image(X,a+s*(b-a))...),x₄))
    panel = sum(w₄.*map(s->line(v[1]+s*(v[2]-v[1]),v[end]+s*(v[3]-v[end])),x₄))
    dA*panel-sum(map((a,b,λ)->iszero(λ) ? zero(X[1]) : λ*line(a,b),v,next(v),dλ))
end

function ahead(x₀,v,dλ,n)
    e = next(v)-v
    all(a->a[1]>x₀,v) && return v,e,dλ
    split(a,b) = reduce(vcat,map((a,b)->SA[a,b],a,b))
    keep(s,cut) = (pick(a,s) = a[1]>x₀ ? s : cut; split(pick.(v,s),pick.(next(v),s)))
    crossing = map((a,e)->a+clamp((x₀-a[1])/(e[1]+eps()),0,1)*e,v,e)
    map(a->SA[max(a[1],x₀),a[2],a[3]],split(v,crossing)),keep(e,n×SA[1,0,0]),keep(dλ,0.)
end

function ∫wavelike(X,(v,e,dλ),n,q)
    r = map(a->image(X,a),next(v)); rv = map(a->primal.(a),r); z = maximum(last,rv)
    z≤-10 && return zero(X[1])
    R = √(-10/min(z,-1e-9)-1)
    G(r,t) = g(r[1],r[2],t)-im*r[3]*(1+t^2)
    dG(r,t) = dg(r[1],r[2],t)-2im*r[3]*t
    function corners(t)
        k = kₓ(t); K(a) = -im*k*(a[1]+a[2]*t)+(1+t^2)*a[3]
        A = map((e,λ)->(q*K(e×n)/K(n)^2+λ)/K(e),e,dλ); next(A)-A
    end
    f(t) = reduce(+,map((γ,r)->imag(γ*exp(im*G(r,t))),corners(t),r))
    tails(t) = mapreduce(i->nsp(t,t->G(r[i],t),t->dG(r[i],t),t->corners(t)[i]),+,eachindex(r))
    wavelength(t) = 6/maximum(r->abs(dg(r[1],r[2],t)),rv)

    singular = vcat(SA[0.,-n[1]/n[2]],map(e->-e[1]/e[2],e))
    stationary = map(r->(√max(0,r[1]^2-8r[2]^2)-r[1])/4r[2],rv)
    critical = map(t->abs(t)<min(R,50) ? t : 0.,vcat(singular,stationary))
    S = minimum(critical),maximum(critical)
    function W(Δg)
        ranges = map(r->finite_ranges(S,t->g(r[1],r[2],t),Δg,R),rv)
        (a,∞₁),(b,∞₂) = minimum(first,ranges),maximum(last,ranges)
        4(∫waves(f,wavelength,a,b)+(∞₂ ? tails(b) : zero(X[1]))-(∞₁ ? tails(a) : zero(X[1])))
    end
    w = W(5.4); isnan(w) ? W(3.6) : w
end
function ∫waves(f::F,wavelength::L,a,b) where {F,L}
    I = zero(f(a))
    while a<b
        c = min(b,a+min(.6+abs(a)/4,.02+wavelength(a)))
        I += quadgl0(f,a,c); a = c
    end; I
end
