# Black-box planar comparisons only. Graphics stay disabled.
Sys.setenv(RGL_USE_NULL="TRUE")
source("references/r/oracle_helpers.R")
generator <- "references/r/cycle3_sliders_oracles.R"
read_matrix <- function(dim,coords) {
    file <- tempfile(fileext=".nts")
    on.exit(unlink(file))
    text <- paste(c(paste("1 2L",ncol(coords),"0",paste0("Dim=",dim)),"A B",
                    apply(coords,1,paste,collapse=" ")),collapse="\n")
    writeLines(text,file)
    m <- geomorph::readland.nts(file)
    expected <- lapply(1:2,function(i) rows(m[,,i]))
    case(paste0("landmarks-",dim),list(step("lm","read_nts",source=text)),
         list(expect("lm.values",expected)),"read_nts")
}
nts <- list(read_matrix(2,rbind(c(0,0,1,0,0,1),c(0,0,1,0,0,2))),
            read_matrix(3,rbind(c(0,0,0,1,0,0,0,1,0,0,0,1),c(1,1,1,2,1,1,1,2,1,1,1,2))))
write_oracle("oracles/data/nts_matrix.r.json",nts,c("geomorph","jsonlite"),generator,
             "geomorph::readland.nts on labelled planar and spatial matrices.")

a <- cbind(c(0,.75,2,2,0),c(0,0,0,2,2))
b <- a
b[2,1] <- 1.25
x <- array(c(a,b,(a+b)/2),dim=c(5,2,3))
tensor <- function(v) lapply(seq_len(dim(v)[3]),function(i) rows(v[,,i]))
checks <- list()
probe <- function(theta,proc) {
    y <- x
    r <- matrix(c(cos(theta),-sin(theta),sin(theta),cos(theta)),2)
    for(i in 1:3) y[,,i] <- y[,,i]%*%r
    fit <- geomorph::gpagen(y,curves=matrix(1:3,1),PrinAxes=FALSE,ProcD=proc,
                            Proj=FALSE,print.progress=FALSE,tol=1e-13,max.iter=30)
    z <- fit$coords[,,1]
    # Recover the original chord frame from the two fixed endpoints.
    d <- z[3,]-z[1,]
    e <- z[2,]-z[1,]
    2*det(rbind(d,e))/sum(d^2)
}
notes <- "Morpho::slider2d on equal and opposite offsets from a midpoint, one straight slider."
for(method in c("bending","procrustes")) {
    # A numerical diagnostic, excluded as an expected value. In a straight
    # chord test any admissible pure tangent update has zero perpendicular motion.
    offsets <- sapply(c(0,pi/4,pi/2),probe,proc=method=="procrustes")
    notes <- paste(notes,method,"gpagen signed normal offsets under 0, 45, 90 degrees of global rotation",
                   paste(sprintf("%.8g",offsets),collapse=", "),". Exclude this non-equivariant comparator.")
    fit <- Morpho::slider2d(x,SMvector=2,outlines=list(1:3),iterations=150,tol=1e-22,
                            silent=TRUE,bending=method=="bending")
    checks[[length(checks)+1]] <- case(paste0("slider-",method),list(step("s","slide_semilandmarks",
          x=tensor(x),curves=vec(0:2),method=method,tolerance=1e-12)),
          list(expect("s.values",tensor(fit),rtol=1e-10,atol=1e-10,
                 reason="Convergence of two independent sequences of tangent updates at unit scale")),
          "slide_semilandmarks")
}
# A separate geometry diagnostic on six straight edges. Use complex
# coordinates for proper rotations and project directly along each chord.
base <- rbind(c(0,0),c(4,0),c(3.5,2.5),c(.5,2))
frac <- rbind(c(.2,.5,.8), c(.3,.45,.7), c(.15,.55,.9), c(.25,.6,.75), c(.1,.4,.85), c(.35,.5,.65))
jitter <- rbind(c(0,0,0,0),c(.1,-.05,.2,.1),c(-.1,.1,-.15,.05),c(.05,.15,.1,-.1),c(-.05,-.1,.05,.2),c(.15,.05,-.1,-.15))
A <- simplify2array(lapply(1:6,function(i) {
    rbind(base[1:2,],base[3:4,]+matrix(jitter[i,],2,byrow=TRUE),cbind(4*frac[i,],0))
}))
sliders <- rbind(c(1,5,6),c(5,6,7),c(6,7,2))
getfit <- function(k) geomorph::gpagen(A,curves=sliders,ProcD=TRUE,Proj=FALSE,max.iter=k,print.progress=FALSE)$coords
cx <- function(x) complex(real=x[,1],imaginary=x[,2])
size <- function(z) sqrt(sum(Mod(z-mean(z))^2))
unit <- function(z) (z-mean(z))/size(z)
rotate <- function(z,mu) z*exp(1i*Arg(sum(Conj(z)*mu)))
gram <- function(z) Re(outer(unit(z),Conj(unit(z))))
fraction <- function(z) Re((z[5:7]-z[1])/(z[2]-z[1]))
slide <- function(z,mu) {
    d <- z[sliders[,3]]-z[sliders[,1]]
    z[5:7] <- z[5:7]+d*Re((mu[5:7]-z[5:7])/d)
    z
}
one <- getfit(1)
full <- getfit(NULL)
y <- apply(A,3,function(z)unit(cx(z)))
first <- apply(one,3,cx)
aligned <- apply(y,2,rotate,mu=y[,1])
initial <- aligned
for(i in 1:100) aligned <- apply(y,2,rotate,mu=rowMeans(aligned))
bar <- rowMeans(aligned)
gap <- function(target) abs(fraction(slide(aligned[,1],target))[1]-fraction(first[,1])[1])
notes <- paste(notes,sprintf(paste("gpagen ProcD=TRUE. First specimen, first slider,",
    "absolute chord-fraction errors with GPA target normalised %.5g or raw %.5g (norm %.8g)."),
    gap(unit(bar)),gap(bar),size(bar)))
aligned <- initial
mu <- rowMeans(aligned)
for(i in 1:9) {
    aligned <- apply(aligned,2,slide,mu=mu)
    if (i %in% c(1,9)) {
        expected <- if (i==1) first else apply(full,3,cx)
        err <- max(abs(apply(aligned,2,gram)-apply(expected,2,gram)))
        stopifnot(err < 1e-12)
        notes <- paste(notes,sprintf("Specimen-one alignment and raw initial target, step %d maximum centred unit Gram error %.4g.",i,err))
    }
    aligned <- apply(aligned,2,rotate,mu=mu)
    mu <- rowMeans(aligned)
    mu <- mu/size(mu)
}

# Pair equal-size shapes about a curved reference. The first pair differs
# by opposite shears plus tangent offsets at 5 and 7. Ignoring coupling
# would also move 6, destroying the zero-energy affine solution.
curved <- function(id,ref,delta,bending,iterations) {
    x <- simplify2array(list(ref+delta,ref-delta))
    path <- c(1,5:7,2)
    fit <- Morpho::slider2d(x,SMvector=5:7,outlines=list(path),initproc=TRUE,
                            iterations=iterations,tol=1e-22,silent=TRUE,bending=bending)
    moved <- apply(abs(fit-x),1,max)
    stopifnot(max(moved[1:4]) < 1e-12, sum(moved > .01) >= 2)
    if (iterations == 1 && bending) stopifnot(min(moved[5:7]) > .01)
    method <- if(bending) "bending" else "procrustes"
    case(paste(id,method,sep="-"),list(step("s","slide_semilandmarks",
         x=tensor(x),curves=vec(path-1),method=method,max_iter=iterations,tolerance=1e-12)),
         list(expect("s.values",tensor(fit),rtol=0,atol=if(iterations==1 && bending) 5e-10 else 1e-12,
                     reason="Individual coordinates, allowing numerical differences in the TPS solve"),
              expect("s.attrs.sliding.converged",iterations>1,compare="exact")),
         "slide_semilandmarks")
}
ref <- rbind(c(-2,0),c(2,0),c(-2.5,2.25),c(2.5,2.25),c(-1,-1.25),c(0,-2),c(1,-1.25))
delta <- .12*ref[,2:1]
delta[5,] <- delta[5,]+c(-.14,.14)
delta[7,] <- delta[7,]+c(-.14,-.14)
checks[[length(checks)+1]] <- curved("curved-shear",ref,delta,TRUE,100)

# The second pair has identical initial chords and no translation,
# rotation or scale contrast. Isolate the first simultaneous update
# before the packages' mean-reference iteration conventions diverge.
ref <- rbind(c(-3,0),c(3,0),c(-2,2.5),c(2,2.5),c(-1,-1.5),c(0,-2),c(1,-1.5))
delta <- rbind(c(0,0),c(0,0),c(0,.30),c(-.24,-.18),c(.12,-.06),c(0,0),c(.12,-.06))
for(bending in c(TRUE,FALSE)) {
    checks[[length(checks)+1]] <- curved("curved-one-step",ref,delta,bending,1)
}
notes <- paste(notes,"Morpho::slider2d on three adjacent sliders, both individual specimens.",
               "Opposite shears to convergence (bending), then a distinct arc for one coupled",
               "step (bending and Procrustes). The one-step probes deliberately do not converge.")
write_oracle("oracles/morphometrics/slider_morpho.r.json",checks,c("Morpho","geomorph","jsonlite"),
             generator,notes)
