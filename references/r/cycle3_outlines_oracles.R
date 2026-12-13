# Independent quadrature, trigonometric and geometric comparisons. Haines &
# Crampton (2000) Appendix and the PAST 5.4 incoming-chord tangent angles.
source("references/r/oracle_helpers.R")
out <- list()
theta <- (0:31)*2*pi/32
rad <- 1+.2*cos(2*theta)+.1*sin(3*theta)
poly <- cbind(rad*cos(theta),rad*sin(theta))
f <- Momocs::rfourier(poly,nb.h=5)
out[[1]] <- case("momocs-angular",list(step("p","polar_fourier",x=list(rows(poly)),center=vec(c(0,0)),points=32,harmonics=5)),
                 list(expect("p.cosine",rows(t(f$an)),atol=1e-12),expect("p.sine",rows(t(f$bn)),atol=1e-12),
                      expect("p.mean_radius",vec(f$ao/2))),"polar_fourier")
contours <- list(poly,poly%*%diag(c(1,1.2)),poly%*%diag(c(.78,1)),poly%*%matrix(c(1,.12,.17,.9),2))
perim <- sapply(contours,function(z) Momocs::coo_perim(rbind(z,z[1,])))
profiles <- t(sapply(contours,function(z) {
    m <- rbind(z,z[1,])
    arc <- c(0,cumsum(sqrt(rowSums(diff(m)^2))))
    v <- apply(m,2,function(coord) approx(arc,coord,xout=(0:39)*max(arc)/40)$y)
    chords <- diff(rbind(v[40,],v))
    w <- complex(real=chords[,1],imaginary=chords[,2])
    c(0,cumsum(Arg(w[-1]/w[-40]))) - (0:39)*2*pi/40
}))
pca <- stats::prcomp(profiles)
out[[2]] <- case("angle-pca",list(step("e","eigenshapes",x=lapply(contours,rows),points=40)),
          list(expect("e.perimeter",vec(perim)),expect("e.profiles",rows(profiles),atol=1e-12),
               expect("e.eigenvalues",vec(pca$sdev[1:3]^2),atol=1e-12)),"eigenshapes")
out[[2]]$evidence <- "shared-definition"

# Obtain each tangent by solving explicitly for a circumcentre, then
# integrate theta(s)-s directly, with adaptive quadrature on each arc.
n <- 15
t <- seq(0,2*pi,length.out=n+1)[1:n]
z <- cbind(1.35*cos(t)+.08*sin(2*t),sin(t)+.055*cos(3*t))
neighbors <- function(i) 1+(i-1)%%n
arg <- function(v) atan2(v[2],v[1])
tangent <- sapply(1:n,function(i) {
    triangle <- z[neighbors(c(i-1,i,i+1)),]
    offset <- sweep(triangle[c(1,3),],2,triangle[2,])
    center <- solve(2*offset,rowSums(offset^2))
    arg(-center)+pi/2
})
wrap <- function(x) atan2(sin(x),cos(x))
tangent <- tangent[1]+c(0,cumsum(wrap(diff(c(tangent,tangent[1])))))
integral <- function(f) integrate(f,0,1,rel.tol=1e-12,abs.tol=1e-13)$value
lengths <- correction <- numeric(n)
for(i in 1:n) {
    delta <- z[neighbors(i+1),]-z[i,]
    bearing <- arg(delta)
    angle <- function(t) tangent[i]*(1-t)+tangent[i+1]*t-bearing
    solve_angle <- function(c) integral(function(t) sin(angle(t)+c*t*(1-t)))
    correction[i] <- uniroot(solve_angle,c(-3,3),tol=1e-13)$root
    lengths[i] <- sqrt(sum(delta^2))/integral(function(t) cos(angle(t)+correction[i]*t*(1-t)))
}
s <- 2*pi*c(0,cumsum(lengths))/sum(lengths)
coef <- sapply(2:8,function(k) Reduce("+",lapply(1:n,function(i) {
    h <- s[i+1]-s[i]
    integral_part <- function(basis) integral(function(t) {
        pos <- s[i]+h*t
        angle <- tangent[i]*(1-t)+tangent[i+1]*t+correction[i]*t*(1-t)
        (angle-pos)*basis(k*pos)*h/(2*pi)
    })
    c(integral_part(cos),-integral_part(sin))
})))
out[[3]] <- case("hc-direct-integral",list(step("h","hangle",x=list(rows(z)),harmonics=8)),
                list(expect("h.a",rows(t(coef[1,])),atol=1e-11,reason="Adaptive quadrature on each arc"),
                     expect("h.b",rows(t(coef[2,])),atol=1e-11,reason="Adaptive quadrature on each arc"),
                     expect("h.perimeter",vec(sum(lengths)))),"hangle")
for(model in c("logarithmic","archimedes")) {
    x <- seq(0,3*pi,length.out=40)
    y <- 2+.09*x+.04*sin(3*x)
    log <- model=="logarithmic"
    radii <- if(log) exp(y) else y
    fit <- lm(y~x)
    a <- if(log) exp(coef(fit)[1]) else coef(fit)[1]
    pred <- if(log) exp(fitted(fit)) else fitted(fit)
    points <- cbind(radii*cos(x)-3,radii*sin(x)+2)
    out[[length(out)+1]] <- case(paste0("polar-lm-",model),list(step("s","fit_spiral",x=rows(points),
                  center=vec(c(-3,2)),model=model)),list(expect("s.a",unname(a)),expect("s.b",unname(coef(fit)[2])),
                  expect("s.fitted",vec(pred)),expect("s.rss",sum((radii-pred)^2))),"fit_spiral")
    out[[length(out)]]$evidence <- "shared-definition"
}
write_oracle("oracles/morphometrics/outline_geometries.r.json",out,c("stats","Momocs","jsonlite"),
        "references/r/cycle3_outlines_oracles.R",
        "Momocs radial Fourier at vertex rays and closed perimeter. prcomp on cumulative chord turns. Independent circumcentres, uniroot and adaptive quadrature of tangent angles. lm on known polar positions.")
