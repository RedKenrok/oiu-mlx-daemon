# Generated from Commands and Configuration; verified by OIUCoreTests.

_oiu() {
    local cur prev
    cur="${COMP_WORDS[COMP_CWORD]}"
    if [[ ${COMP_CWORD} -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "bench cache calibrate doctor env help install load logs models reload remote serve settings status uninstall unload --version --help" -- "${cur}") )
        return
    fi
    case "${COMP_WORDS[1]}" in
        serve|install)
            COMPREPLY=( $(compgen -W "--config --cache-directory --cache-memory-mb --context-window --copy-drafts --embedding-storage --expert-memory-gb --http-api-key-file --http-insecure-address --http-port --idle-seconds --int8-prefill --keep-warm-on-battery --keep-warm-seconds --kv-bits --max-output-tokens --memory-guard --model --model-id --model-idle-seconds --models-directory --mtp --mtp-drafts --prefill-step-size --preload --prompt-kernels --queue-size --record-requests --snapshot-interval --socket --ssd-cache-gb --temperature --tls-address --tls-api-key-file --tls-bonjour --tls-certificate --tls-key --tls-port --wire-memory" -- "${cur}") )
            ;;
        unload)
            COMPREPLY=( $(compgen -W "--timeout --weights-only --if-idle --config --json" -- "${cur}") )
            ;;
        load)
            COMPREPLY=( $(compgen -W "--config --json" -- "${cur}") )
            ;;
        bench)
            COMPREPLY=( $(compgen -W "--prompt-tokens --output-tokens --runs --config --json" -- "${cur}") )
            ;;
        status)
            COMPREPLY=( $(compgen -W "--watch --interval --config --json" -- "${cur}") )
            ;;
    esac
}

complete -F _oiu oiu
