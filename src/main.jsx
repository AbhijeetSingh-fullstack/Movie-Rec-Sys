import React, { useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { AlertCircle, ArrowRight, Check, ChevronDown, Compass, Film, Heart, LoaderCircle, Menu, RefreshCw, Search, Sparkles, Star, X } from 'lucide-react'
import './styles.css'

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api'

async function api(path, options = {}) {
  const response = await fetch(`${API}${path}`, options)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(data.error || 'Something went wrong')
  return data
}

const palette = [
  ['#d36b3c', '#211516'], ['#47657a', '#101b28'], ['#806c37', '#201b12'],
  ['#6f4767', '#211323'], ['#4d6e59', '#121d19'], ['#865040', '#221411'],
]

let activePosterMovie = null

function art(title, index = 0) {
  const [a, b] = palette[index % palette.length]
  const selectedPoster = activePosterMovie?.title === title ? `url(${posterUrl(activePosterMovie)}), ` : ''
  return { background: `${selectedPoster}linear-gradient(90deg, rgba(9,17,31,.98) 0%, rgba(9,17,31,.72) 48%, rgba(9,17,31,.12) 100%), radial-gradient(circle at 72% 20%, ${a} 0%, transparent 34%), linear-gradient(145deg, ${b}, #0c0e13 78%)`, backgroundSize: activePosterMovie?.title === title ? 'auto 100%, cover, cover, cover' : 'cover', backgroundPosition: activePosterMovie?.title === title ? 'right 34px center, center, center, center' : 'center', backgroundRepeat: activePosterMovie?.title === title ? 'no-repeat, no-repeat, no-repeat, no-repeat' : 'no-repeat' }
}

function posterUrl(movie) {
  return `${API}/poster?movie_id=${movie.movie_id}`
}

function handlePosterError(event, movie) {
  event.currentTarget.style.display = 'none'
}

function GenreSelect({ value, genres, onChange }) {
  const [open, setOpen] = useState(false)
  const options = ['All', ...genres.map(item => item.name)]

  return <div className={`genre-select ${open ? 'open' : ''}`}>
    <button className="genre-select-trigger" type="button" onClick={() => setOpen(current => !current)} aria-haspopup="listbox" aria-expanded={open}>
      <Compass size={16} /><span>{value}</span><ChevronDown size={15} />
    </button>
    {open && <div className="genre-options" role="listbox" aria-label="Choose a genre">
      {options.map(option => <button key={option} type="button" role="option" aria-selected={option === value} className={option === value ? 'selected' : ''} onClick={() => { onChange(option); setOpen(false) }}>{option}</button>)}
    </div>}
  </div>
}

function GenreQuick({ genres, value, onChange }) {
  return <div className="genre-quick"><span>Browse genres</span><div>{genres.slice(0, 8).map(item => <button key={item.name} className={value === item.name ? 'active' : ''} onClick={() => onChange(item.name)}>{item.name}</button>)}</div></div>
}

function SearchSuggestions({ items, open, anchorRef, onChoose }) {
  const [position, setPosition] = useState(null)

  useEffect(() => {
    if (!open || !anchorRef.current) return undefined
    const updatePosition = () => {
      const rect = anchorRef.current.parentElement.getBoundingClientRect()
      setPosition({ top: rect.bottom + 8, left: rect.left, width: rect.width })
    }
    updatePosition()
    window.addEventListener('resize', updatePosition)
    window.addEventListener('scroll', updatePosition, true)
    return () => { window.removeEventListener('resize', updatePosition); window.removeEventListener('scroll', updatePosition, true) }
  }, [open, anchorRef])

  if (!open || !position || !items.length) return null
  return <div className="search-suggestions" style={position} role="listbox" aria-label="Search suggestions">
    <div className="suggestion-heading">MOVIES, ACTORS & DIRECTORS</div>
    {items.map(item => <button key={item.movie_id} type="button" onClick={() => onChoose(item)}>
      <span className="suggestion-icon"><Film size={15} /></span><span className="suggestion-copy"><strong>{item.title}</strong><small>{item.highlights?.slice(0, 3).join(' · ') || item.genres?.slice(0, 2).join(' · ')}</small></span><ArrowRight size={14} />
    </button>)}
  </div>
}

function App() {
  const [discover, setDiscover] = useState(null)
  const [query, setQuery] = useState('')
  const [genre, setGenre] = useState('All')
  const [movies, setMovies] = useState([])
  const [selected, setSelected] = useState(null)
  const [recommendations, setRecommendations] = useState([])
  const [loading, setLoading] = useState(true)
  const [recLoading, setRecLoading] = useState(false)
  const [error, setError] = useState('')
  const [mobileNav, setMobileNav] = useState(false)
  const [page, setPage] = useState(0)
  const [hasMore, setHasMore] = useState(false)
  const [loadingMore, setLoadingMore] = useState(false)
  const [suggestions, setSuggestions] = useState([])
  const [suggestionsOpen, setSuggestionsOpen] = useState(false)
  const [favorites, setFavorites] = useState(() => JSON.parse(localStorage.getItem('cinematch-favorites') || '[]'))
  const searchRef = useRef(null)

  const genres = useMemo(() => discover?.genres?.slice(0, 12) || [], [discover])

  useEffect(() => {
    api('/discover').then(data => { setDiscover(data); setMovies(data.featured || []) }).catch(() => setError('CineMatch could not connect to the recommendation engine. Start the API on port 8000.')).finally(() => setLoading(false))
  }, [])

  useEffect(() => {
    localStorage.setItem('cinematch-favorites', JSON.stringify(favorites))
  }, [favorites])

  useEffect(() => {
    const onKeyDown = event => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') { event.preventDefault(); searchRef.current?.focus() }
      if (event.key === 'Escape') { setSelected(null); setMobileNav(false) }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    const timer = setTimeout(() => {
      if (!discover) return
      setLoadingMore(false)
      const params = new URLSearchParams({ q: query, genre, limit: '24', offset: '0' })
      api(`/movies?${params}`, { signal: controller.signal }).then(data => { setMovies(data.items || []); setPage(0); setHasMore((data.items || []).length < data.total) }).catch(error => { if (error.name !== 'AbortError') setError('Could not load the movie library.') })
    }, 260)
    return () => { clearTimeout(timer); controller.abort() }
  }, [query, genre, discover])

  useEffect(() => {
    const cleanQuery = query.trim()
    if (cleanQuery.length < 2 || !discover) { setSuggestions([]); setSuggestionsOpen(false); return undefined }
    const controller = new AbortController()
    const timer = setTimeout(() => {
      api(`/movies?${new URLSearchParams({ q: cleanQuery, genre, limit: '7', offset: '0' })}`, { signal: controller.signal })
        .then(data => { setSuggestions(data.items || []); setSuggestionsOpen(true) })
        .catch(error => { if (error.name !== 'AbortError') setSuggestions([]) })
    }, 180)
    return () => { clearTimeout(timer); controller.abort() }
  }, [query, genre, discover])

  const chooseMovie = async (movie) => {
    activePosterMovie = movie
    setSuggestionsOpen(false)
    setSelected(movie); setRecommendations([]); setRecLoading(true); setError('')
    try { const data = await api(`/recommend?movie_id=${movie.movie_id}&k=12`); setSelected(data.movie); setRecommendations(data.recommendations || []) } catch { setError('Recommendations are temporarily unavailable.') } finally { setRecLoading(false) }
  }

  const randomPick = async () => { try { const m = await api(`/random?genre=${encodeURIComponent(genre)}`); chooseMovie(m) } catch { setError('Could not pick a surprise movie.') } }

  const loadMore = async () => {
    setLoadingMore(true)
    try { const nextPage = page + 1; const params = new URLSearchParams({ q: query, genre, limit: '24', offset: String(nextPage * 24) }); const data = await api(`/movies?${params}`); setMovies(current => [...current, ...(data.items || [])]); setPage(nextPage); setHasMore((nextPage + 1) * 24 < data.total) } catch { setError('Could not load more movies.') } finally { setLoadingMore(false) }
  }

  const toggleFavorite = movie => setFavorites(current => current.some(item => item.movie_id === movie.movie_id) ? current.filter(item => item.movie_id !== movie.movie_id) : [movie, ...current].slice(0, 50))
  const isFavorite = movie => favorites.some(item => item.movie_id === movie.movie_id)
  const reset = () => { setQuery(''); setGenre('All'); setError('') }

  return <div className="app-shell">
    <header className="topbar"><a className="brand" href="#top"><span className="brand-mark"><Film size={18} /></span><span>Cine<span>Match</span></span></a><nav className={mobileNav ? 'nav open' : 'nav'}><a href="#discover" onClick={() => setMobileNav(false)}>Discover</a><a href="#favorites" onClick={() => setMobileNav(false)}>Saved <span className="nav-count">{favorites.length}</span></a><a href="#genres" onClick={() => setMobileNav(false)}>Genres</a><a href="#how" onClick={() => setMobileNav(false)}>How it works</a></nav><button className="mobile-menu" aria-label="Toggle navigation" onClick={() => setMobileNav(!mobileNav)}>{mobileNav ? <X /> : <Menu />}</button><button className="surprise small" onClick={randomPick}><Sparkles size={15} /> Surprise me</button></header>

    <GenreQuick genres={genres} value={genre} onChange={setGenre} />
    <SearchSuggestions items={suggestions} open={suggestionsOpen} anchorRef={searchRef} onChoose={chooseMovie} />
    <main id="top">
      <section className="hero"><div className="hero-copy"><div className="eyebrow"><span className="live-dot" /> PERSONALIZED MOVIE DISCOVERY</div><h1>Find a movie<br /><em>worth watching.</em></h1><p className="hero-text">Tell us what you loved. CineMatch finds the next story you’ll want to get lost in.</p><div className="search-wrap"><Search size={20} /><input ref={searchRef} value={query} onChange={e => setQuery(e.target.value)} aria-label="Search movies" placeholder="Search movies, actors, or keywords..." /><kbd>⌘ K</kbd>{query && <button aria-label="Clear search" className="clear-search" onClick={() => setQuery('')}><X size={15} /></button>}</div><div className="hero-actions"><button className="surprise" onClick={randomPick}><Sparkles size={17} /> Pick for me <ArrowRight size={17} /></button><span className="library-note"><span>{discover?.total_movies?.toLocaleString() || '—'}</span> films in your library</span></div></div><div className="hero-art"><div className="orbit orbit-one" /><div className="orbit orbit-two" /><div className="floating-poster poster-a" style={art('')}>INTER<br /><b>STELLAR</b><small>Beyond the stars</small></div><div className="floating-poster poster-b" style={art('', 1)}>THE<br /><b>GRAND<br />BUDAPEST</b></div><div className="floating-poster poster-c" style={art('', 3)}>THE<br /><b>GODFATHER</b><small>An offer you can’t refuse</small></div><div className="hero-glow" /></div></section>

      {error && <div className="error-banner" role="alert"><AlertCircle size={16} />{error}<button onClick={() => setError('')} aria-label="Dismiss error"><X size={15} /></button></div>}
      <section className="content" id="discover"><div className="section-heading"><div><div className="eyebrow muted">YOUR NEXT FAVORITE</div><h2>{query || genre !== 'All' ? 'Explore the library' : 'Made for movie people'}</h2></div><div className="filters"><div className="select-wrap"><Compass size={16} /><select value={genre} onChange={e => setGenre(e.target.value)} aria-label="Filter by genre"><option>All</option>{genres.map(g => <option key={g.name}>{g.name}</option>)}</select><ChevronDown size={15} /></div><button className="refresh" onClick={reset}><RefreshCw size={15} /> Reset</button></div></div>
        {loading ? <div className="loading"><LoaderCircle className="spin" /> Loading your cinema...</div> : <><div className="movie-grid">{movies.map((movie, i) => <MovieCard key={movie.movie_id} movie={movie} index={i} onClick={chooseMovie} favorite={isFavorite(movie)} onFavorite={toggleFavorite} />)}{movies.length === 0 && <div className="empty">No movies found. Try another search.</div>}</div>{hasMore && <button className="load-more" onClick={loadMore} disabled={loadingMore}>{loadingMore ? <LoaderCircle className="spin" size={16} /> : <PlusIcon />} {loadingMore ? 'Loading...' : 'Load more movies'}</button>}</>}
      </section>

      <section className="saved-section" id="favorites"><div className="section-heading"><div><div className="eyebrow muted">YOUR SHORTLIST</div><h2>Saved for later <span className="count-badge">{favorites.length}</span></h2></div></div>{favorites.length ? <div className="movie-grid">{favorites.slice(0, 6).map((movie, i) => <MovieCard key={movie.movie_id} movie={movie} index={i + 4} onClick={chooseMovie} favorite onFavorite={toggleFavorite} />)}</div> : <div className="saved-empty"><Heart size={20} /><span>Save movies you want to remember. Your shortlist stays on this device.</span></div>}</section>

      <section className="genre-strip" id="genres"><div className="section-heading compact"><div><div className="eyebrow muted">BROWSE BY MOOD</div><h2>What are you in the mood for?</h2></div></div><div className="genre-list">{genres.slice(0, 8).map((g, i) => <button key={g.name} className="genre-pill" onClick={() => { setGenre(g.name); document.querySelector('#discover').scrollIntoView({ behavior: 'smooth' }) }}><span style={{ background: palette[i % palette.length][0] }} />{g.name}<small>{g.count}</small></button>)}</div></section>
      <section className="how" id="how"><div className="how-copy"><div className="eyebrow muted">THE CINE MATCH METHOD</div><h2>Less scrolling.<br /><em>More watching.</em></h2><p>Our recommendation engine reads what makes each movie tick — genres, themes, cast, and creative DNA — to surface films that feel made for you.</p></div><div className="steps"><div><b>01</b><span><strong>Choose a film</strong><small>Start with anything you’ve loved.</small></span></div><div><b>02</b><span><strong>We find the DNA</strong><small>Thousands of movie connections, mapped.</small></span></div><div><b>03</b><span><strong>Get your next watch</strong><small>Recommendations with real reasons.</small></span></div></div></section>
    </main>

    {selected && <div className="modal-backdrop" role="presentation" onClick={() => setSelected(null)}><div className="recommend-modal" role="dialog" aria-modal="true" aria-label={`Recommendations for ${selected.title}`} onClick={e => e.stopPropagation()}><button className="close" onClick={() => setSelected(null)} aria-label="Close recommendations"><X /></button><div className="modal-feature" style={art(selected.title, 2)}><div className="modal-overlay"><div className="eyebrow">SELECTED FOR YOU</div><h2>{selected.title}</h2><div className="tags">{selected.genres.map(g => <span key={g}>{g}</span>)}</div></div></div><div className="recommend-body"><div className="modal-summary-row"><p className="modal-summary">{selected.snippet}</p><button className={`modal-save ${isFavorite(selected) ? 'active' : ''}`} onClick={() => toggleFavorite(selected)}>{isFavorite(selected) ? <Check size={15} /> : <Heart size={15} />} {isFavorite(selected) ? 'Saved' : 'Save'}</button></div><div className="recommend-title"><div><div className="eyebrow muted">BECAUSE YOU LIKE THIS</div><h3>More like <em>{selected.title}</em></h3></div><Star size={20} fill="currentColor" /></div>{recLoading ? <div className="loading"><LoaderCircle className="spin" /> Finding your matches...</div> : <div className="recommend-grid">{recommendations.map((m, i) => <MovieCard key={m.movie_id} movie={m} index={i + 2} onClick={chooseMovie} compact favorite={isFavorite(m)} onFavorite={toggleFavorite} />)}</div>}</div></div></div>}
  </div>
}

function PlusIcon() { return <span className="plus-icon">+</span> }
function MovieCard({ movie, index, onClick, compact, favorite, onFavorite }) { return <div className={compact ? 'movie-card compact-card' : 'movie-card'}><button className="movie-hit" onClick={() => onClick(movie)} aria-label={`Get recommendations for ${movie.title}`}><div className="poster" style={art(movie.title, index)}><img src={posterUrl(movie)} alt={`${movie.title} movie poster`} loading="lazy" onError={event => handlePosterError(event, movie)} /><span className="poster-label">{movie.title.split(' ').map(w => w[0]).join('').slice(0, 3)}</span><span className="poster-title">{movie.title}</span><span className="poster-shine" /></div><div className="movie-info"><h3>{movie.title}</h3><div className="movie-meta">{movie.genres?.slice(0, 2).join(' · ')}</div>{movie.match_percent && <div className="match"><span>{movie.match_percent}% match</span><i style={{ width: `${movie.match_percent}%` }} /></div>}</div></button><button className={`favorite-btn ${favorite ? 'active' : ''}`} onClick={() => onFavorite(movie)} aria-label={favorite ? `Remove ${movie.title} from saved` : `Save ${movie.title}`}>{favorite ? <Heart size={14} fill="currentColor" /> : <Heart size={14} />}</button></div> }

createRoot(document.getElementById('root')).render(<App />)
