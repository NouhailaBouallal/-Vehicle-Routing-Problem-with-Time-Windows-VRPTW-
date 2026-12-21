# ==========================================================
# INTERFACE R SHINY - PROJET VRPTW (VERSION FINALE)
# A placer dans le dossier vrptw_project, a cote de backend_cli.py
#
#   setwd("chemin/vers/vrptw_project")
#   install.packages(c("shiny", "processx"))     # une seule fois
#   shiny::runApp()
# ==========================================================
library(shiny)
if (!requireNamespace("processx", quietly = TRUE)) stop("Installe processx : install.packages('processx')")

# ---------------------------------------------------------- utilitaires
norm_path <- function(p) gsub("\\\\", "/", trimws(gsub('"', "", p)))

lire_instance <- function(f) {
  l <- readLines(f, warn = FALSE)
  p <- strsplit(trimws(l), "\\s+")
  ok <- vapply(p, function(x) length(x) == 7 && grepl("^[0-9]+$", x[1]), logical(1))
  df <- as.data.frame(do.call(rbind, lapply(p[ok], as.numeric)))
  names(df) <- c("id", "x", "y", "demande", "ready", "due", "service")
  i <- grep("CAPACITY", l)[1]
  v <- as.numeric(strsplit(trimws(l[i + 1]), "\\s+")[[1]])
  list(df = df, nveh = v[1], cap = v[2], nom = trimws(l[1]))
}

famille_de <- function(nom) {
  n <- toupper(tools::file_path_sans_ext(basename(nom)))
  if (grepl("_", n)) sub("_.*", "", n) else if (startsWith(n, "RC")) substr(n, 1, 3) else substr(n, 1, 2)
}

resume_instance <- function(f) {
  I <- lire_instance(f); cl <- I$df[-1, ]
  data.frame(instance = toupper(tools::file_path_sans_ext(basename(f))), famille = famille_de(f),
             clients = nrow(cl), capacite = I$cap, demande_moy = mean(cl$demande),
             largeur_fenetre_moy = mean(cl$due - cl$ready), service_moy = mean(cl$service),
             camions_min_LB = ceiling(sum(cl$demande) / I$cap), stringsAsFactors = FALSE)
}

faisable_seul <- function(I) {
  d <- I$df; dep <- d[1, ]; cl <- d[-1, ]
  dist <- sqrt((cl$x - dep$x)^2 + (cl$y - dep$y)^2)
  arr <- pmax(dist, cl$ready)
  all(arr <= cl$due & arr + cl$service + dist <= dep$due)
}

couleur_cat <- function(cat) ifelse(cat == "Exacte", "seagreen", ifelse(cat == "Heuristique", "steelblue", "darkorange"))

tracer_echelle <- function(d, titre) {
  validate(need(nrow(d) > 0 && length(unique(d$Taille)) >= 2, paste0(titre, " : il faut au moins 2 tailles.")))
  m <- unique(d$method); cl <- rainbow(length(m))
  plot(range(d$Taille), range(pmax(d$time_s, 1e-4)), type = "n", log = "y",
       xlab = "Nombre de clients", ylab = "Temps (s, echelle log)", main = titre)
  for (i in seq_along(m)) {
    s <- d[d$method == m[i], ]; s <- s[order(s$Taille), ]
    lines(s$Taille, pmax(s$time_s, 1e-4), type = "b", pch = 16, lwd = 2, col = cl[i])
  }
  legend("topleft", legend = m, col = cl, lwd = 2, pch = 16, bty = "n", cex = .8)
}

# ---------------------------------------------------------- interface
ui <- fluidPage(
  titlePanel("VRPTW - Comparaison d'algorithmes (Exact / Heuristique / Metaheuristique)"),
  sidebarLayout(
    sidebarPanel(width = 3,
                 textInput("python", "Commande Python", "python"),
                 textInput("script", "Script backend", file.path(getwd(), "backend_cli.py")),
                 textInput("dossier", "Dossier des instances", file.path(getwd(), "data", "homberger_1000")),
                 actionButton("scan", "Chercher les instances"),
                 selectInput("fichier", "Instance", choices = character(0)),
                 textOutput("scan_msg"),
                 textInput("fichier_direct", "OU chemin complet du fichier .TXT (prioritaire)", ""),
                 hr(),
                 selectInput("preset", "Configuration rapide",
                             c("-- choisir --" = "", "Exact : n = 5 a 10" = "exact", "Moyenne : 500 clients" = "moyenne",
                               "Grande : 1000 clients" = "grande", "Passage a l'echelle : 10, 100, 500, 1000" = "echelle")),
                 textInput("tailles", "Tailles (nb de clients)", "10, 500, 1000"),
                 checkboxGroupInput("a_exact", "Methode exacte (n <= 20)",
                                    c("Branch & Bound" = "bb", "Programmation dynamique" = "dp", "Force brute" = "bf", "MILP (HiGHS)" = "milp"),
                                    selected = c("bb", "dp")),
                 checkboxGroupInput("a_heur", "Methode heuristique",
                                    c("Plus proche voisin" = "nn", "Greedy EDD" = "edd", "NN + 2-opt" = "ls2", "Recherche locale complete" = "ls"),
                                    selected = c("nn", "edd")),
                 checkboxGroupInput("a_meta", "Methode metaheuristique",
                                    c("Recuit simule" = "sa", "Algorithme genetique" = "ga", "Colonies de fourmis" = "aco"),
                                    selected = c("sa", "ga")),
                 sliderInput("t_exact", "Temps max exact (s)", 5, 120, 15),
                 sliderInput("t_ls", "Temps max recherche locale (s)", 5, 120, 10),
                 sliderInput("t_meta", "Temps max metaheuristique (s)", 5, 300, 30),
                 actionButton("lancer", "Lancer", class = "btn-primary"),
                 actionButton("stop", "Arreter"),
                 br(), br(), textOutput("etat")
    ),
    mainPanel(width = 9,
              uiOutput("ui_taille"),
              tabsetPanel(
                tabPanel("1. Instance",
                         verbatimTextOutput("info"),
                         plotOutput("plot_inst", height = 620)),
                tabPanel("2. Dataset (60 instances)",
                         actionButton("scan_ds", "Analyser toutes les instances du dossier"),
                         helpText("Clique d'abord sur 'Chercher les instances' (colonne de gauche)."),
                         tableOutput("table_ds_fam"),
                         plotOutput("plot_ds", height = 380),
                         tableOutput("table_ds")),
                tabPanel("3. Journal", verbatimTextOutput("log")),
                tabPanel("4. Resultats",
                         downloadButton("dl_csv", "Telecharger les resultats (CSV)"),
                         tableOutput("table"),
                         plotOutput("barres", height = 560)),
                tabPanel("5. Routes", uiOutput("ui_algo"), plotOutput("plot_routes", height = 600)),
                tabPanel("6. Convergence", plotOutput("plot_conv", height = 450)),
                tabPanel("7. Echelle & exact", plotOutput("plot_scale", height = 480)),
                tabPanel("8. Familles / toutes les instances",
                         fluidRow(
                           column(4, radioButtons("multi_mode", "Instances a traiter",
                                                  c("6 familles (C1, C2, R1, R2, RC1, RC2 : X_10_1)" = "six",
                                                    "TOUTES les instances du dossier (60)" = "toutes"))),
                           column(4, checkboxGroupInput("multi_algos", "Algorithmes",
                                                        c("Plus proche voisin" = "nn", "Greedy EDD" = "edd", "NN + 2-opt" = "ls2",
                                                          "Recuit simule" = "sa", "Algorithme genetique" = "ga", "Colonies de fourmis" = "aco"),
                                                        selected = c("nn", "edd", "sa", "ga"))),
                           column(4, sliderInput("multi_t", "Temps par metaheuristique (s)", 3, 60, 5),
                                  checkboxInput("multi_reset", "Repartir de zero (effacer les anciens resultats)", FALSE),
                                  actionButton("lancer_multi", "Lancer", class = "btn-primary"))),
                         helpText("Le calcul est reprenable : les instances deja traitees ne sont pas refaites. Suivre l'avancement dans l'onglet 3 (Journal)."),
                         tableOutput("table_multi_algo"),
                         plotOutput("plot_multi", height = 420),
                         tableOutput("table_multi_best"))
              )
    )
  )
)

# ---------------------------------------------------------- serveur
server <- function(input, output, session) {
  rv <- reactiveValues(proc = NULL, logdir = NULL, run_dir = NULL, running = FALSE, tick = 0)
  multi_dir <- file.path(getwd(), "results", "interface", "multi")
  fichiers <- reactiveVal(character(0))
  msg <- reactiveVal("")
  ds <- reactiveVal(NULL)
  output$scan_msg <- renderText(msg())
  
  # ---- scan des instances
  do_scan <- function() {
    d <- norm_path(input$dossier)
    if (!dir.exists(d)) { msg(paste("Dossier introuvable :", d)); return() }
    fs <- list.files(d, pattern = "\\.txt$", ignore.case = TRUE, full.names = TRUE, recursive = TRUE)
    if (length(fs)) fs <- fs[vapply(fs, function(f) any(grepl("CAPACITY", readLines(f, n = 10, warn = FALSE))), logical(1))]
    if (!length(fs)) { msg(paste("Aucune instance (.TXT avec CAPACITY) dans :", d)); return() }
    names(fs) <- basename(fs)
    fichiers(fs)
    sel <- fs[grep("C1_10_1", fs, ignore.case = TRUE)[1]]
    if (is.na(sel)) sel <- fs[1]
    updateSelectInput(session, "fichier", choices = fs, selected = sel)
    msg(paste(length(fs), "instances trouvees."))
  }
  observeEvent(input$scan, do_scan())
  observeEvent(TRUE, do_scan(), once = TRUE)
  
  fichier_eff <- reactive({
    f <- norm_path(input$fichier_direct)
    if (nzchar(f)) f else input$fichier
  })
  inst <- reactive({ f <- fichier_eff(); req(f, file.exists(f)); lire_instance(f) })
  
  # ---- presets
  observeEvent(input$preset, {
    p <- input$preset
    if (p == "exact") {
      updateTextInput(session, "tailles", value = "5, 6, 7, 8, 9, 10")
      updateCheckboxGroupInput(session, "a_exact", selected = c("bb", "dp", "bf"))
      updateCheckboxGroupInput(session, "a_heur", selected = c("nn", "edd"))
      updateCheckboxGroupInput(session, "a_meta", selected = character(0))
    } else if (p == "moyenne") {
      updateTextInput(session, "tailles", value = "500")
      updateCheckboxGroupInput(session, "a_exact", selected = character(0))
      updateCheckboxGroupInput(session, "a_heur", selected = c("nn", "edd", "ls2"))
      updateCheckboxGroupInput(session, "a_meta", selected = c("sa", "ga", "aco"))
    } else if (p == "grande") {
      updateTextInput(session, "tailles", value = "1000")
      updateCheckboxGroupInput(session, "a_exact", selected = character(0))
      updateCheckboxGroupInput(session, "a_heur", selected = c("nn", "edd", "ls2"))
      updateCheckboxGroupInput(session, "a_meta", selected = c("sa", "ga", "aco"))
    } else if (p == "echelle") {
      updateTextInput(session, "tailles", value = "10, 100, 500, 1000")
      updateCheckboxGroupInput(session, "a_exact", selected = c("bb", "dp"))
      updateCheckboxGroupInput(session, "a_heur", selected = c("nn", "edd"))
      updateCheckboxGroupInput(session, "a_meta", selected = c("sa", "ga"))
    }
  })
  
  # ---- lancement / arret des processus Python
  demarrer <- function(args, logdir) {
    dir.create(logdir, recursive = TRUE, showWarnings = FALSE)
    rv$proc <- processx::process$new(input$python, args, stdout = file.path(logdir, "log.txt"),
                                     stderr = "2>&1", cleanup_tree = TRUE, wd = getwd())
    rv$logdir <- logdir; rv$running <- TRUE
  }
  verif_pret <- function() {
    if (isTRUE(rv$running)) { showNotification("Un calcul est deja en cours", type = "warning"); return(FALSE) }
    if (!file.exists(input$script)) { showNotification("backend_cli.py introuvable (champ 'Script backend')", type = "error"); return(FALSE) }
    TRUE
  }
  
  observeEvent(input$lancer, {
    if (!verif_pret()) return()
    algos <- c(input$a_exact, input$a_heur, input$a_meta)
    if (!length(algos)) { showNotification("Choisis au moins un algorithme", type = "warning"); return() }
    f <- fichier_eff(); req(f)
    if (!file.exists(f)) { showNotification("Fichier d'instance introuvable", type = "error"); return() }
    outdir <- file.path(getwd(), "results", "interface", paste0("run_", format(Sys.time(), "%Y%m%d_%H%M%S")))
    args <- c("-u", input$script, "--mode", "run", "--fichier", f, "--tailles", gsub(" ", "", input$tailles),
              "--algos", paste(algos, collapse = ","), "--temps-exact", input$t_exact,
              "--temps-ls", input$t_ls, "--temps-meta", input$t_meta, "--out", outdir)
    rv$run_dir <- outdir
    demarrer(args, outdir)
  })
  
  observeEvent(input$lancer_multi, {
    if (!verif_pret()) return()
    if (!length(input$multi_algos)) { showNotification("Choisis au moins un algorithme", type = "warning"); return() }
    d <- norm_path(input$dossier)
    if (!dir.exists(d)) { showNotification("Dossier des instances introuvable", type = "error"); return() }
    dir.create(multi_dir, recursive = TRUE, showWarnings = FALSE)
    if (isTRUE(input$multi_reset) && file.exists(file.path(multi_dir, "multi.csv"))) file.remove(file.path(multi_dir, "multi.csv"))
    filtre <- if (input$multi_mode == "six") "c1_10_1,c2_10_1,r1_10_1,r2_10_1,rc1_10_1,rc2_10_1" else ""
    args <- c("-u", input$script, "--mode", "multi", "--dossier", d, "--filtre", filtre,
              "--algos", paste(input$multi_algos, collapse = ","), "--temps-ls", input$t_ls,
              "--temps-meta", input$multi_t, "--out", multi_dir)
    demarrer(args, multi_dir)
    showNotification("Calcul lance. Voir l'onglet 3 (Journal).", type = "message")
  })
  
  observeEvent(input$stop, {
    if (!is.null(rv$proc) && rv$proc$is_alive()) rv$proc$kill_tree()
    rv$running <- FALSE; rv$tick <- rv$tick + 1
  })
  observe({
    invalidateLater(1000)
    isolate({
      if (isTRUE(rv$running)) {
        if (!rv$proc$is_alive()) rv$running <- FALSE
        rv$tick <- rv$tick + 1
      }
    })
  })
  session$onSessionEnded(function() { p <- isolate(rv$proc); if (!is.null(p) && p$is_alive()) p$kill_tree() })
  
  output$etat <- renderText({ if (isTRUE(rv$running)) "Calcul en cours..." else if (is.null(rv$logdir)) "Pret." else "Termine." })
  output$log <- renderText({
    rv$tick
    f <- file.path(rv$logdir, "log.txt")
    if (is.null(rv$logdir) || !file.exists(f)) return("(aucune execution)")
    paste(tail(readLines(f, warn = FALSE), 100), collapse = "\n")
  })
  
  lire_csv <- function(dir, nom) {
    f <- file.path(dir, nom)
    if (is.null(dir) || !file.exists(f) || file.size(f) == 0) return(NULL)
    tryCatch(read.csv(f, stringsAsFactors = FALSE, encoding = "UTF-8"), error = function(e) NULL)
  }
  
  # ======================= 1. INSTANCE =======================
  output$info <- renderText({
    I <- inst(); n <- nrow(I$df) - 1
    sprintf("%s\nClients : %d | vehicules : %d | capacite : %d\nDemande totale : %d (minimum %d vehicules)\nFenetre du depot : [%d, %d]\nChaque client est faisable seul : %s",
            I$nom, n, I$nveh, I$cap, sum(I$df$demande), ceiling(sum(I$df$demande) / I$cap), I$df$ready[1], I$df$due[1],
            if (faisable_seul(I)) "oui" else "NON")
  })
  output$plot_inst <- renderPlot({
    I <- inst(); d <- I$df; cl <- d[-1, ]; n <- nrow(cl)
    par(mfrow = c(2, 2), mar = c(4, 4, 3, 1))
    pal <- hcl.colors(10, "viridis")
    plot(cl$x, cl$y, pch = 16, cex = .7, col = pal[cut(cl$demande, 10, labels = FALSE)], asp = 1,
         xlab = "x", ylab = "y", main = "Position des clients (couleur = demande)")
    points(d$x[1], d$y[1], pch = 8, cex = 2.5, col = "red", lwd = 2)
    hist(cl$demande, col = "steelblue", border = "white", main = "Distribution des demandes", xlab = "Demande")
    o <- order(cl$ready)
    plot(range(cl$ready, cl$due), c(1, n), type = "n", xlab = "Temps", ylab = "Clients (tries)",
         main = "Fenetres de temps [ready, due]")
    segments(cl$ready[o], seq_len(n), cl$due[o], seq_len(n), col = "darkorange")
    hist(cl$due - cl$ready, col = "seagreen", border = "white", main = "Largeur des fenetres de temps", xlab = "due - ready")
  })
  
  # ======================= 2. DATASET =======================
  observeEvent(input$scan_ds, {
    fs <- fichiers()
    if (!length(fs)) { showNotification("Clique d'abord sur 'Chercher les instances'", type = "warning"); return() }
    L <- NULL
    withProgress(message = "Analyse des instances...", value = 0, {
      L <- lapply(seq_along(fs), function(i) { incProgress(1 / length(fs)); resume_instance(fs[i]) })
    })
    ds(do.call(rbind, L))
  })
  output$table_ds_fam <- renderTable({
    d <- ds(); validate(need(!is.null(d), "Clique sur 'Analyser toutes les instances du dossier'."))
    fo <- aggregate(cbind(demande_moy, largeur_fenetre_moy, service_moy, camions_min_LB) ~ famille, data = d, FUN = mean)
    fo$nb_instances <- as.integer(table(d$famille)[fo$famille])
    fo$clients <- as.integer(tapply(d$clients, d$famille, function(x) x[1])[fo$famille])
    fo$capacite_Q <- as.integer(tapply(d$capacite, d$famille, function(x) x[1])[fo$famille])
    fo[, c("famille", "nb_instances", "clients", "capacite_Q", "demande_moy", "largeur_fenetre_moy", "service_moy", "camions_min_LB")]
  }, digits = 1)
  output$plot_ds <- renderPlot({
    d <- ds(); validate(need(!is.null(d), ""))
    par(mfrow = c(1, 3), mar = c(4, 4, 3, 1))
    barplot(tapply(d$largeur_fenetre_moy, d$famille, mean), col = "seagreen", main = "Largeur moyenne des fenetres", las = 2)
    barplot(tapply(d$demande_moy, d$famille, mean), col = "steelblue", main = "Demande moyenne", las = 2)
    barplot(tapply(d$camions_min_LB, d$famille, mean), col = "darkorange", main = "Camions minimum (borne inf.)", las = 2)
  })
  output$table_ds <- renderTable({ d <- ds(); validate(need(!is.null(d), "")); d }, digits = 1)
  
  # ======================= RESULTATS (run) =======================
  res0 <- reactive({ rv$tick; lire_csv(rv$run_dir, "resultats.csv") })
  res <- reactive({ d <- res0(); validate(need(!is.null(d) && nrow(d) > 0, "Pas encore de resultats. Clique sur Lancer.")); d })
  tailles_dispo <- reactive({ d <- res0(); if (is.null(d) || !nrow(d)) numeric(0) else sort(unique(d$Taille)) })
  
  output$ui_taille <- renderUI({
    t <- tailles_dispo(); if (!length(t)) return(NULL)
    selectInput("taille_vue", "Taille affichee (nb de clients)", t, selected = isolate(input$taille_vue), width = "300px")
  })
  res_taille <- reactive({
    d <- res(); req(input$taille_vue)
    d <- d[d$Taille == as.numeric(input$taille_vue), , drop = FALSE]
    validate(need(nrow(d) > 0, "Pas de resultats pour cette taille."))
    d$gap_vs_best_pct <- round(100 * (d$total_distance - min(d$total_distance)) / min(d$total_distance), 2)
    d
  })
  
  cols_aff <- c("method", "category", "num_vehicles", "total_distance", "total_duration", "tw_compliance_pct",
                "feasible", "gap_vs_best_pct", "time_s", "status")
  output$table <- renderTable({ d <- res_taille(); d[, intersect(cols_aff, names(d)), drop = FALSE] }, digits = 2)
  output$dl_csv <- downloadHandler(
    filename = function() paste0("resultats_vrptw_", format(Sys.time(), "%Y%m%d_%H%M%S"), ".csv"),
    content = function(file) write.csv(res(), file, row.names = FALSE)
  )
  
  output$barres <- renderPlot({
    d <- res_taille(); cl <- rev(couleur_cat(d$category))
    par(mfrow = c(2, 2), mar = c(4, 12, 3, 1))
    barplot(rev(d$total_distance), names.arg = rev(d$method), horiz = TRUE, las = 1, col = cl, main = "Distance totale", cex.names = .8)
    barplot(rev(d$num_vehicles), names.arg = rev(d$method), horiz = TRUE, las = 1, col = cl, main = "Nombre de vehicules", cex.names = .8)
    barplot(rev(d$time_s), names.arg = rev(d$method), horiz = TRUE, las = 1, col = cl, main = "Temps d'execution (s)", cex.names = .8)
    barplot(rev(d$gap_vs_best_pct), names.arg = rev(d$method), horiz = TRUE, las = 1, col = cl, main = "Ecart a la meilleure distance (%)", cex.names = .8)
  })
  
  # ======================= 5. ROUTES =======================
  output$ui_algo <- renderUI({
    d <- res0(); if (is.null(d) || !nrow(d)) return(helpText("Pas encore de resultats."))
    fluidRow(column(3, selectInput("taille_r", "Taille", sort(unique(d$Taille)), selected = isolate(input$taille_r))),
             column(9, selectInput("algo_r", "Algorithme", unique(d$method), selected = isolate(input$algo_r), width = "100%")))
  })
  output$plot_routes <- renderPlot({
    req(input$taille_r, input$algo_r)
    r <- lire_csv(rv$run_dir, "routes.csv"); validate(need(!is.null(r), "Pas de routes."))
    r <- r[r$Taille == as.numeric(input$taille_r) & r$Algorithme == input$algo_r, ]
    validate(need(nrow(r) > 0, "Pas de routes pour ce choix."))
    d <- inst()$df
    r$x <- d$x[match(r$Client, d$id)]; r$y <- d$y[match(r$Client, d$id)]
    ids <- unique(r$Route); cl <- rainbow(length(ids))
    plot(range(r$x), range(r$y), type = "n", asp = 1, xlab = "x", ylab = "y",
         main = sprintf("%s - %s clients - %d vehicules", input$algo_r, input$taille_r, length(ids)))
    for (i in seq_along(ids)) { s <- r[r$Route == ids[i], ]; s <- s[order(s$Ordre), ]; lines(s$x, s$y, col = cl[i], lwd = 1.3) }
    points(r$x[r$Client != 0], r$y[r$Client != 0], pch = 16, cex = .5)
    points(d$x[1], d$y[1], pch = 8, cex = 2.5, col = "red", lwd = 2)
  })
  
  # ======================= 6. CONVERGENCE =======================
  output$plot_conv <- renderPlot({
    rv$tick
    cv <- lire_csv(rv$run_dir, "convergence.csv")
    validate(need(!is.null(cv) && nrow(cv) > 0, "Pas de courbe (il faut lancer au moins une metaheuristique : SA, GA ou ACO)."))
    req(input$taille_vue)
    cv <- cv[cv$Taille == as.numeric(input$taille_vue), ]
    validate(need(nrow(cv) > 0, "Pas de courbe pour cette taille."))
    panels <- list()
    for (a in unique(cv$Algorithme)) {
      s <- cv[cv$Algorithme == a, ]
      panels[[length(panels) + 1]] <- list(a, s[s$Serie != "temperature", ])
      if ("temperature" %in% s$Serie) panels[[length(panels) + 1]] <- list(paste(a, "- temperature"), s[s$Serie == "temperature", ])
    }
    par(mfrow = c(1, length(panels)), mar = c(4, 4, 3, 1))
    for (p in panels) {
      s <- p[[2]]; ser <- unique(s$Serie); cl <- rainbow(length(ser))
      plot(range(s$X), range(s$Y), type = "n", xlab = "Iteration / generation", ylab = "Valeur", main = p[[1]], cex.main = .9)
      for (i in seq_along(ser)) { t <- s[s$Serie == ser[i], ]; lines(t$X, t$Y, col = cl[i], lwd = 2) }
      legend("topright", legend = ser, col = cl, lwd = 2, bty = "n", cex = .8)
    }
  })
  
  # ======================= 7. ECHELLE & EXACT =======================
  output$plot_scale <- renderPlot({
    d <- res()
    par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
    tracer_echelle(d[d$category == "Exacte", ], "Methodes exactes : explosion du temps")
    tracer_echelle(d[d$category != "Exacte", ], "Heuristiques et metaheuristiques")
  })
  
  # ======================= 8. FAMILLES / TOUTES =======================
  multi0 <- reactive({ rv$tick; lire_csv(multi_dir, "multi.csv") })
  multi <- reactive({
    m <- multi0(); validate(need(!is.null(m) && nrow(m) > 0, "Pas encore de resultats multi-instances."))
    m$gap <- ave(m$total_distance, m$Instance, FUN = function(x) 100 * (x - min(x)) / min(x))
    m
  })
  output$table_multi_algo <- renderTable({
    m <- multi()
    a <- aggregate(cbind(num_vehicles, total_distance, gap, time_s) ~ method, data = m, FUN = mean)
    a$victoires <- as.integer(tapply(m$gap < 1e-9, m$method, sum)[a$method])
    a$instances <- as.integer(table(m$method)[a$method])
    names(a)[names(a) == "gap"] <- "ecart_moyen_pct"
    a
  }, digits = 2)
  output$plot_multi <- renderPlot({
    m <- multi()
    par(mfrow = c(1, 2), mar = c(5, 4, 3, 1))
    tab <- tapply(m$gap, list(m$method, m$Famille), mean)
    barplot(tab, beside = TRUE, col = rainbow(nrow(tab)), main = "Ecart moyen (%) par famille",
            legend.text = rownames(tab), args.legend = list(x = "topright", cex = .65, bty = "n"))
    v <- tapply(m$gap < 1e-9, m$method, sum)
    par(mar = c(5, 12, 3, 1))
    barplot(rev(v), horiz = TRUE, las = 1, col = "darkorange", main = "Nombre de victoires", cex.names = .8)
  })
  output$table_multi_best <- renderTable({
    m <- multi(); b <- m[m$gap < 1e-9, c("Instance", "Famille", "method", "num_vehicles", "total_distance", "time_s")]
    b[!duplicated(b$Instance), ]
  }, digits = 2)
}

shinyApp(ui, server)
