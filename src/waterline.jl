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
    r = map(a->image(X,a),v); rv = map(a->primal.(a),r); z = maximum(last,rv)
    z≤-10 && return zero(X[1])
    R = √(-10/min(z,-1e-9)-1)
    e,λ = next(v)-v,c*map(waterline,v,next(v))
    steep = e[argmax(map(e->abs(e[3]),e))]; τ = steep-(steep⋅n)*n
    K(t,a) = -im*kₓ(t)*(a[1]+a[2]*t)+(1+t^2)*a[3]
    G(r,t) = g(r[1],r[2],t)-im*r[3]*(1+t^2)
    dG(r,t) = dg(r[1],r[2],t)-2im*r[3]*t
    strengths(t) = map((e,λ)->q*(τ⋅(e×n))/K(t,τ)-λ,e,λ)
    edges(t) = imag(reduce(+,map((B,r,e)->B*average_exp(im*G(r,t),K(t,e)),strengths(t),r,e)))
    corners(t) = (A = map((B,e)->iszero(e) ? zero(B) : B/K(t,e),strengths(t),e); prev(A)-A)
    tails(t) = mapreduce(i->nsp(t,t->G(r[i],t),t->dG(r[i],t),t->corners(t)[i]),+,eachindex(r))
    rate(t) = maximum(r->abs(dg(r[1],r[2],t)),rv)

    stationary = map(r->(√max(0,r[1]^2-8r[2]^2)-r[1])/4r[2],rv)
    critical = map(t->abs(t)<min(R,50) ? t : 0.,vcat(SA[0.],stationary,map(e->-e[1]/e[2],e)))
    S = minimum(critical),maximum(critical)
    ranges = map(r->finite_ranges(S,t->g(r[1],r[2],t),5.4,R),rv)
    (a,∞₁),(b,∞₂) = minimum(first,ranges),maximum(last,ranges)
    m = ceil(Int,(b-a)*max(rate(a),rate(b))/4π); h = (b-a)/m
    line = mapreduce(i->quadgl0(edges,a+(i-1)*h,a+i*h),+,1:m)
    4(line+(∞₂ ? tails(b) : zero(line))-(∞₁ ? tails(a) : zero(line)))
end
average_exp(a,d) = abs2(d)<1e-2 ? exp(a+d/2)*(1+d^2/24+d^4/1920) : (exp(a+d)-exp(a))/d
