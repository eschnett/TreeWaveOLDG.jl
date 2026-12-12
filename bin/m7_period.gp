# Run gnuplot in the output directory of bin/m7_period.jl.
set terminal pngcairo size 1620,1080 enhanced font "Liberation Sans,18"
set output "resolution.png"
set multiplot layout 2,2 rowsfirst margins .092,.97,.115,.805 spacing .111,.14
set border 3
set tics nomirror out
set grid ytics lc rgb "#e1e5e9" back
set style line 1 lc rgb "#90683e" lw 2
set style line 2 lc rgb "#1e6498" lw 2
set style line 3 lc rgb "#008169" lw 2
set label 1 "M7  |  First radial period after hand-over" at screen .53,.96 center font ",25"
set label 2 "Each curve compares d/4 with d/6 at the same time. Force panels show the larger absolute difference across the two bodies." at screen .53,.912 center font ",15"
set label 3 "Time since hand-over" at screen .53,.04 center font ",16"
set xrange [0:16.05]
set xtics 0,2,16
unset key
names="baseline4 cubic4 local4"
legend(k) = (k==1?"Instantaneous cubic":k==2?"Relative fit + projection":"Relative fit + projection + local quintic")
do for [k=1:3] {
    x=.104+(k-1)*.27
    set arrow k from screen x,.867 to screen (x+.033),.867 nohead ls k
    set label 10+k legend(k) at screen (x+.041),.867 left font ",16"
}
set title "Unwrapped phase difference (μrad)"
plot for [k=1:3] "trace.tsv" u 3:(strcol(1) eq word(names,k)?1e6*$4:1/0) w l ls k
set title "Separation rate difference (10^{-8})"
plot for [k=1:3] "trace.tsv" u 3:(strcol(1) eq word(names,k)?1e8*$5:1/0) w l ls k
set logscale y
set format y '10^{%L}'
set title "Radial force difference"
plot for [k=1:3] "trace.tsv" u 3:(strcol(1) eq word(names,k)?$6:1/0) w l ls k
set title "Tangential force difference"
plot for [k=1:3] "trace.tsv" u 3:(strcol(1) eq word(names,k)?$7:1/0) w l ls k
unset multiplot
