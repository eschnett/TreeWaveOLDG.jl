# The exact option set of the five-period Fir runs. Expand before the
# binary driver reads options or compares checkpoint arguments. Retain
# implicit binary defaults (e.g. window, v and q2) in that signature.
function expand_m7_baseline!(args)
    "--m7-baseline" in args || return args
    filter!(!=("--m7-baseline"), args)
    defaults = ("--levels=3", "--w0=4", "--R1=100", "--hshell=1", "--rx1=200",
                "--rx2=210", "--tend=96.5", "--every=1", "--inspiral",
                "--instantaneous", "--truncate-first", "--relative-proxy",
                "--accepted-forces", "--hdiv=4", "--degree-width=3")
    key(a) = first(split(a, '='; limit=2))
    given = Set(key(a) for a in args)
    for a in defaults
        key(a) in given || push!(args, a)
    end
    return args
end
