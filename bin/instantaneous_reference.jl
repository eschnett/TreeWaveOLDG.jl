# Reference for the fused CPU projection, using the original independent
# scalar calls and the full field at every trial.
function reference_rates!(rates, base, p, state, scratch=projection_scratch(p.wave, p.tables))
    sources = EB.instant_sources(p, state)
    supports = map(ParticleSupport, p.models, state)
    fill!(rates, zero(eltype(rates)))
    for i in 1:2
        project_source!(rates, p.wave, p.tables, sources[i], supports;
                        ball=p.sourceball.region, rnear=p.rnear,
                        sourceball=p.sourceball, scratch, var=i, factor=1)
        if p.continuous
            average_shared!(EB.statearray(rates, p.wave.fs), p.shared, i,
                            Val(EB.order(p.wave.element)+1))
        end
    end
    p.motion.truncate_first && EB.truncate_variable!(rates, p.wave, 1)
    rates .+= base
    truncate_state!(rates, p.wave)
    return rates
end
