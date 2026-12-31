module NeumannKelvin

# Useful datatypes & functions
using Reexport
@reexport using TypedTables,StaticArrays
Base.adjoint(t::Table) = permutedims(t)
@reexport using ForwardDiff: derivative,gradient
@reexport using LinearAlgebra: ×,⋅,tr,norm

# Quadrature functions & utilities
include("quad.jl")

# Panel set-up
include("panels.jl")
export measure,panelize

# Panel kernels: integrals of the free-space Green function G=-1/r over panels
import AcceleratedKernels as AK # multi-threaded mapreduce,foreachindex
include("kernels.jl")
export source,∫G

# Fluid domains, whose Green functions satisfy the domain's boundary conditions
include("domains.jl")
include("kelvin.jl")
export Unbounded,Kelvin,kelvin

# Barnes-Hut functions and PanelTree wrapper
include("barneshut.jl")
include("PanelTree.jl")
export PanelTree

# PanelSystem: the panelled boundaries of a fluid domain
include("PanelSystem.jl")
export PanelSystem,bodyarea,bodyvol,Φ,∇Φ,u,cₚ,steadyforce,addedmass

# Direct and matrix-free solver
include("solvers.jl")
export gmressolve!,directsolve!

# Free-surface boundary
include("waterline.jl")

include("FreeSurface.jl")
export FreeSurface,ζ

# Lifting boundary: dipole panels with a trailing wake
include("surfacegradient.jl")
include("Lifting.jl")
export Lifting

# General support functions
components(data,i) = getindex.(data, i)
components(data::AbstractArray{S}) where {S<:SVector{n}} where n = ntuple(i->components(data,i),n)
extent(a) = (p = extrema(a); p[2]-p[1])
zeros_like(array::AbstractArray) = (a = similar(array); a .= 0; a)
"""
    viz(panels::Table, values=panels.dA; vectors=panels.n, kwargs...)
    viz(sys::PanelSystem; freesurf=true, fsargs=(;s=1/2+2πℓ,h=ℓ/3,half=true,x=-2s:h:s,y=0:h:s), kwargs...)

Vizualizes a table of `panels` or a `PanelSystem` in 3D. Panels are colored by the `value` array
and the `vectors` are plotted extending from each panel center. If `freesurf` is true (default) for
a free-surface panel system, the free surface is also plotted. The `fsargs` keyword tuple allows
passing arguments to define the free surface extents and resolution for the `Kelvin` domain, or its `x,y` grid directly.

** Note ** you must load a Makie backend (e.g. GLMakie, WGLMakie or CairoMakie) to use this function.

# Example
    using NeumannKelvin,WGLMakie
    panels = panelize((u,v)->SA[cos(u),cos(v)*sin(u),sin(v)*sin(u)-1.5],0,pi,0,2pi)
    viz(panels,vscale=3) # view panels, normals scaled by 3

    sys = PanelSystem(panels,domain=Kelvin(1/4)) |> directsolve!
    viz(sys;fsargs=(s=2)) # view solution with free surface extent s=2
"""
viz(args...; kwargs...) = @warn "Load a Makie backend for viz functionality."
viz!(args...; kwargs...) = @warn "Load a Makie backend for viz functionality."
function xyζ(sys;kwargs...) # free surface grid & elevation, or nothing
    i = findfirst(b->b isa FreeSurface,sys.boundaries)
    isnothing(i) ? xyζ(sys.domain,sys;kwargs...) : xyζ(sys.boundaries[i],sys)
end
xyζ(::Unbounded,sys;ignore...) = nothing
function xyζ(d::Kelvin,sys;s=1/2+2π*d.ℓ,h=d.ℓ/3,half=true,x=-2s:h:s,y=ifelse(half,0,-s):h:s)
    return x,y,ζ(x,y,sys) .* d.ℓ
end
function xyζ(fs::FreeSurface,sys)
    x,y,_ = reshape.(components(fs.x),Ref(size(fs.fsm)))
    return x,y,ζ(fs,sys) .* fs.ℓ
end
loadNURBS(args...;kwargs...) = @warn "Load NURBS and FileIO for loadNURBS functionality."
export viz,viz!,components,extent,loadNURBS

# Initialize chebregions on precompile instead of when `using NeumannKelvin`
__init__() = chebregions[] = (makecheb(eps(),1;tol=1e-6,f=(x,y,z)->Ngk(x,y,z)-Nlog(x,y,z)),makecheb(1,4;tol=1e-6),makecheb(4,10;tol=1e-6),makecheb(1e-2,1;xfrm=r2R,tol=1e-4,f=farN))
end