# Adaptivity figure: relative H1 error versus unknowns for six problems, Haar-detail indicator versus
# the exact-error oracle, with the uniform 128 x 128 grid for comparison. Legend in the first panel.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Adaptivity-Cases.plt   (EPS without the -e option)
# Included at width=\textwidth (5.15in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 5.15in,3.4in", fmt)
set output "Adaptivity-Cases." . fmt
load "common.gp"

#set grid
set logscale x
set logscale y
set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xr [1e2:1e6]
set yr [1e-5:1]
set xtics (1e2, 1e4, 1e6)

files = "face_omega_1.25pi face_omega_1.50pi face_omega_1.75pi face_omega_1.95pi two_singularities boundary_layer"
# panel names (ω = wedge angle at the end of the traction-free face)
array N[6] = ["{/:Italic ω} = 1.25π", "{/:Italic ω} = 1.5π", "{/:Italic ω} = 1.75π", \
              "{/:Italic ω} = 1.95π", "two singular points", "boundary layer"]

set multiplot layout 2,3 margins 0.09,0.98,0.11,0.98 spacing 0.07,0.1
do for [i=1:6] {
    f = "data/adapt_" . word(files, i) . ".csv"
    set label 1 N[i] at graph 0.95, graph 0.92 right font ",8"
    if (i == 1 || i == 4) { set ylabel "relative {/:Italic H}^1 error"; set format y "10^{/*0.7 %L}" } \
    else { unset ylabel; set format y "" }
    if (i >= 4) { set xlabel "unknowns"; set format x "10^{/*0.7 %L}" } else { unset xlabel; set format x "" }
    if (i == 1) { set key bottom left } else { unset key }
    plot f using 1:2 title "indicator" w lp ls 1 ps 0.35, \
         f using 3:4 title "oracle"    w lp ls 2 ps 0.3, \
         f using 5:6 title "uniform 128^2" w p ls 3 pt 4 ps 0.8
}
unset multiplot
