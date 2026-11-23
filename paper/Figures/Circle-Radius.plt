# Allen-Cahn shrinking circle (a): squared radius versus time, with the sharp-interface law R0^2 - 2 eps^2 t.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Circle-Radius.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Circle-Radius." . fmt
load "common.gp"

#set grid
#set logscale x
#set logscale y

set xlabel "{/:Italic t}"
set ylabel "{/:Italic R}^2"
set xr [0:40]
set yr [0.05:0.1]
set xtics 10
set ytics 0.01
set format y "%.2f"
set key top right

R0 = 0.3; eps = 0.02
plot "data/ac_circle.csv" using 1:2   title "64^2, {/:Bold D}_2"        w l ls 2, \
     ""                   using 4:5   title "64^2, {/:Bold D}_2^{(4)}"  w l ls 4, \
     ""                   using 7:8   title "128^2, {/:Bold D}_2^{(4)}" w l ls 5, \
     ""                   using 10:11 title "256^2, {/:Bold D}_2^{(4)}" w l ls 1, \
     R0**2 - 2 * eps**2 * x title "{/:Italic R}_0^2 − 2{/:Italic ε}^2{/:Italic t}" w l ls 3
