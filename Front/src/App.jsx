import { useState } from 'react'
import axios from 'axios'
import { 
  Upload, BarChart3, Activity, FileText, AlertCircle, Loader2, 
  BookOpen, ZoomIn, ZoomOut, RotateCcw, Info, TrendingUp, CheckCircle, XCircle, Hash
} from 'lucide-react'

const API_URL = "http://localhost:8000"

// 📚 Dictionnaire des données German Credit
const DATA_DICTIONARY = {
  target: { name: "Risque de Crédit", values: { 0: "Mauvais", 1: "Bon" } },
  features: {
    checking_status: { name: "Statut Compte Courant", values: { 0: "< 0 DM", 1: "0-200 DM", 2: ">= 200 DM", 3: "Aucun" } },
    duration: { name: "Durée", unit: "mois" },
    credit_history: { name: "Historique Crédit" },
    purpose: { name: "Objectif" },
    credit_amount: { name: "Montant Crédit", unit: "DM" },
    savings_status: { name: "Épargne", values: { 0: "< 100 DM", 1: "100-500", 2: "500-1000", 3: ">= 1000", 4: "Inconnu" } },
    employment: { name: "Emploi", values: { 0: "Sans", 1: "< 1 an", 2: "1-4 ans", 3: "4-7 ans", 4: ">= 7 ans" } },
    installment_commitment: { name: "Taux Endettement" },
    personal_status: { name: "État Civil" },
    other_parties: { name: "Garants" },
    residence_since: { name: "Résidence", unit: "ans" },
    property_magnitude: { name: "Propriété" },
    age: { name: "Âge", unit: "ans" },
    other_payment_plans: { name: "Autres Prêts" },
    housing: { name: "Logement" },
    existing_credits: { name: "Crédits Existants" },
    job: { name: "Profession" },
    num_dependents: { name: "Personnes à charge" },
    own_telephone: { name: "Téléphone" },
    foreign_worker: { name: "Travailleur Étranger" }
  }
}

function App() {
  const [file, setFile] = useState(null)
  const [previewData, setPreviewData] = useState([])
  const [columns, setColumns] = useState([])
  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState("")
  const [showDictionary, setShowDictionary] = useState(false)
  const [zoom, setZoom] = useState(1)

  // États pour la simulation
  const [simData, setSimData] = useState({
    checking_status: 2, duration: 12, credit_history: 2, purpose: 1, 
    credit_amount: 2500, savings_status: 1, employment: 2, installment_commitment: 2, 
    personal_status: 0, other_parties: 0, residence_since: 4, property_magnitude: 2, 
    age: 30, other_payment_plans: 0, housing: 1, existing_credits: 1, 
    job: 2, num_dependents: 1, own_telephone: 1, foreign_worker: 1
  })
  const [predictionResult, setPredictionResult] = useState(null)
  const [loadingSim, setLoadingSim] = useState(false)
  const [clientId, setClientId] = useState(null) // 🆕 ID client simulé

  const handleFileChange = (e) => {
    setFile(e.target.files[0])
    setError("")
    setResults(null)
    setPredictionResult(null)
    setClientId(null)
  }

  const handleUpload = async () => {
    if (!file) return setError("Sélectionnez un fichier CSV.")
    setLoading(true)
    const formData = new FormData()
    formData.append('file', file)
    try {
      const res = await axios.post(`${API_URL}/upload`, formData)
      if (res.data.status === 'success') {
        setPreviewData(res.data.preview)
        setColumns(res.data.columns)
        setError("")
      }
    } catch (err) { setError("Erreur upload.") }
    finally { setLoading(false) }
  }

  const handleAnalyze = async () => {
    setLoading(true)
    try {
      const res = await axios.post(`${API_URL}/analyze`)
      if (res.data.status === 'success') setResults(res.data)
    } catch (err) { setError(err.response?.data?.detail || "Erreur analyse.") }
    finally { setLoading(false) }
  }

  // 🆕 Fonction de simulation avec génération d'ID
  const handleSimulate = async () => {
    setLoadingSim(true)
    setPredictionResult(null)
    setClientId(`CLI-${Math.floor(Math.random() * 900000 + 100000)}`) // Génération ID factice
    
    try {
      const res = await axios.post(`${API_URL}/predict`, simData)
      if (res.data.status === 'success') setPredictionResult(res.data)
    } catch (err) { setError("Erreur simulation (Modèle non entraîné ?)") }
    finally { setLoadingSim(false) }
  }

  const handleSimChange = (field, value) => {
    setSimData({ ...simData, [field]: parseInt(value) })
  }

  return (
    <div className="min-h-screen bg-gray-50 text-gray-800 font-sans">
      <header className="bg-white shadow-sm border-b border-gray-200 sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Activity className="w-8 h-8 text-blue-600" />
            <h1 className="text-xl font-bold text-gray-900">Decision Tree Analytics</h1>
          </div>
          <button onClick={() => setShowDictionary(!showDictionary)} className={`flex items-center gap-2 px-4 py-2 rounded-lg transition ${showDictionary ? 'bg-indigo-600 text-white' : 'bg-gray-100'}`}>
            <BookOpen className="w-4 h-4" /> {showDictionary ? 'Masquer' : 'Dictionnaire'}
          </button>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-6 space-y-6">
        
        {showDictionary && (
          <section className="bg-white p-4 rounded-xl border border-indigo-100 shadow-sm">
            <h2 className="font-bold mb-2">📚 Dictionnaire des Variables</h2>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs">
              {Object.entries(DATA_DICTIONARY.features).map(([k, v]) => (
                <div key={k} className="p-2 bg-gray-50 rounded"><strong>{v.name}:</strong> {k}</div>
              ))}
            </div>
          </section>
        )}

        {/* Upload Section */}
        <section className="bg-white p-6 rounded-xl shadow-sm border border-gray-200">
          <h2 className="text-lg font-semibold mb-4">1. Importer les Données Historiques</h2>
          <div className="flex flex-wrap gap-4 items-center">
            <input type="file" accept=".csv" onChange={handleFileChange} className="block w-full max-w-md text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:bg-blue-50 file:text-blue-700" />
            <button onClick={handleUpload} disabled={loading} className="bg-blue-600 text-white px-6 py-2 rounded-lg hover:bg-blue-700 disabled:opacity-50 flex items-center gap-2">
              {loading ? <Loader2 className="w-4 h-4 animate-spin"/> : <Upload className="w-4 h-4"/>} Uploader
            </button>
          </div>
          {error && <div className="mt-3 p-3 bg-red-50 text-red-700 text-sm rounded-lg flex items-center gap-2"><AlertCircle className="w-4 h-4"/> {error}</div>}
        </section>

        {/* Preview & Analyze */}
        {previewData.length > 0 && (
          <section className="bg-white p-6 rounded-xl shadow-sm border border-gray-200">
            <div className="flex justify-between items-center mb-4">
              <h2 className="text-lg font-semibold">2. Aperçu du Dataset</h2>
              <button onClick={handleAnalyze} disabled={loading} className="bg-green-600 text-white px-6 py-2 rounded-lg hover:bg-green-700 flex items-center gap-2">
                {loading ? <Loader2 className="w-4 h-4 animate-spin"/> : <BarChart3 className="w-5 h-5"/>} Lancer Analyse
              </button>
            </div>
            <div className="overflow-x-auto max-h-64 rounded-lg border border-gray-200">
              <table className="w-full text-sm text-left">
                <thead className="bg-gray-50 sticky top-0">
                  <tr>{columns.map((c, i) => <th key={i} className="px-3 py-2 whitespace-nowrap">{DATA_DICTIONARY.features[c]?.name || c}</th>)}</tr>
                </thead>
                <tbody>{previewData.map((r, i) => <tr key={i} className="border-t hover:bg-gray-50">{columns.map((c, j) => <td key={j} className="px-3 py-2 text-xs">{r[c]}</td>)}</tr>)}</tbody>
              </table>
            </div>
          </section>
        )}

        {/* Results Section */}
        {results && (
          <div className="space-y-6 animate-in fade-in">
            {/* KPI Cards */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="bg-gradient-to-br from-blue-500 to-indigo-600 p-5 rounded-xl text-white shadow-lg">
                <div className="opacity-90 flex items-center gap-2"><TrendingUp className="w-4 h-4"/> Précision Globale</div>
                <div className="text-4xl font-bold mt-1">{results.accuracy}%</div>
                <p className="text-xs mt-1 opacity-80">Performance sur l'ensemble de test</p>
              </div>
              <div className="bg-white p-5 rounded-xl border border-gray-200 shadow-sm">
                <div className="text-gray-500 text-sm flex items-center gap-2"><CheckCircle className="w-4 h-4 text-green-500"/> Classe 1 (Bon)</div>
                <div className="text-2xl font-bold mt-1">{results.report?.['1']?.['f1-score'] ? (results.report['1']['f1-score'] * 100).toFixed(0) : 0}%</div>
                <div className="text-xs text-gray-400">F1-Score (Harmonique)</div>
              </div>
              <div className="bg-white p-5 rounded-xl border border-gray-200 shadow-sm">
                <div className="text-gray-500 text-sm flex items-center gap-2"><XCircle className="w-4 h-4 text-red-500"/> Classe 0 (Mauvais)</div>
                <div className="text-2xl font-bold mt-1">{results.report?.['0']?.['f1-score'] ? (results.report['0']['f1-score'] * 100).toFixed(0) : 0}%</div>
                <div className="text-xs text-gray-400">F1-Score (Harmonique)</div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Metrics */}
              <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-200">
                <h3 className="font-bold mb-4">📊 Métriques Détaillées</h3>
                {['1', '0'].map(c => {
                   const d = results.report?.[c]; if(!d) return null;
                   return (
                     <div key={c} className={`mb-4 p-3 rounded border ${c==='1'?'bg-green-50 border-green-200':'bg-red-50 border-red-200'}`}>
                       <div className="font-bold text-sm mb-2">{c==='1'?'✅ Bon Payeur':'❌ Mauvais Payeur'}</div>
                       <div className="flex justify-between text-xs mb-1"><span>Précision</span><span>{(d.precision*100).toFixed(0)}%</span></div>
                       <div className="w-full bg-gray-200 rounded-full h-1.5"><div className="bg-blue-500 h-1.5 rounded-full" style={{width:`${d.precision*100}%`}}></div></div>
                       <div className="flex justify-between text-xs mt-2 mb-1"><span>Rappel</span><span>{(d.recall*100).toFixed(0)}%</span></div>
                       <div className="w-full bg-gray-200 rounded-full h-1.5"><div className="bg-purple-500 h-1.5 rounded-full" style={{width:`${d.recall*100}%`}}></div></div>
                     </div>
                   )
                })}
              </div>

              {/* Tree */}
              <div className="lg:col-span-2 bg-white p-6 rounded-xl shadow-sm border border-gray-200">
                <div className="flex justify-between items-center mb-4">
                  <h3 className="font-bold"> Arbre de Décision</h3>
                  <div className="flex items-center gap-1 bg-gray-100 rounded p-1">
                    <button onClick={() => setZoom(z => Math.max(0.2, z - 0.1))} className="p-1 hover:bg-white rounded"><ZoomOut className="w-4 h-4"/></button>
                    <span className="text-xs w-10 text-center">{Math.round(zoom*100)}%</span>
                    <button onClick={() => setZoom(z => Math.min(2.5, z + 0.1))} className="p-1 hover:bg-white rounded"><ZoomIn className="w-4 h-4"/></button>
                    <button onClick={() => setZoom(1)} className="p-1 hover:bg-white rounded"><RotateCcw className="w-4 h-4"/></button>
                  </div>
                </div>
                <div className="bg-gray-50 rounded-lg border overflow-hidden flex items-center justify-center min-h-[400px]">
                   <div className="transition-transform duration-200" style={{ transform: `scale(${zoom})` }}>
                     <img src={results.chart} alt="Tree" className="max-w-full h-auto" />
                   </div>
                </div>
                <p className="text-xs text-gray-400 mt-2 text-center">Utilisez les contrôles pour zoomer. L'arbre montre les 2 premiers niveaux de décision.</p>
              </div>
            </div>
            
            {/* Feature Importance */}
            {results.top_features && (
              <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-200">
                <h3 className="font-bold mb-4 flex items-center gap-2"><Info className="w-4 h-4 text-blue-500"/> Variables les Plus Influences</h3>
                <div className="grid md:grid-cols-2 gap-4">
                  {Object.entries(results.top_features).map(([f, imp]) => (
                    <div key={f} className="flex items-center gap-3">
                      <span className="w-32 text-xs font-medium truncate">{DATA_DICTIONARY.features[f]?.name || f}</span>
                      <div className="flex-1 h-2 bg-gray-100 rounded-full overflow-hidden"><div className="h-full bg-indigo-500 rounded-full" style={{width:`${imp*100}%`}}></div></div>
                      <span className="text-xs font-mono w-10 text-right">{(imp*100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* 🔮 SIMULATION SECTION (Avec ID Client) */}
            <section className="bg-gradient-to-r from-indigo-50 to-purple-50 p-6 rounded-xl border border-indigo-200">
              <h2 className="text-xl font-bold mb-2 flex items-center gap-2 text-indigo-800">
                <Activity className="w-6 h-6" /> 🔮 Simuler un Nouveau Dossier Client
              </h2>
              <p className="text-sm text-gray-600 mb-4">Remplissez les champs pour obtenir une prédiction instantanée. Un ID de dossier est généré automatiquement pour la traçabilité.</p>
              
              <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-5 gap-3 mb-4">
                <div><label className="block text-xs font-bold mb-1">Montant (DM)</label><input type="number" value={simData.credit_amount} onChange={(e)=>handleSimChange('credit_amount', e.target.value)} className="w-full p-2 border rounded text-sm bg-white"/></div>
                <div><label className="block text-xs font-bold mb-1">Durée (mois)</label><input type="number" value={simData.duration} onChange={(e)=>handleSimChange('duration', e.target.value)} className="w-full p-2 border rounded text-sm bg-white"/></div>
                <div><label className="block text-xs font-bold mb-1">Âge</label><input type="number" value={simData.age} onChange={(e)=>handleSimChange('age', e.target.value)} className="w-full p-2 border rounded text-sm bg-white"/></div>
                <div><label className="block text-xs font-bold mb-1">Épargne</label><select value={simData.savings_status} onChange={(e)=>handleSimChange('savings_status', e.target.value)} className="w-full p-2 border rounded text-sm bg-white"><option value="0">&lt;100</option><option value="1">100-500</option><option value="2">500-1000</option><option value="3">&gt;1000</option></select></div>
                <div><label className="block text-xs font-bold mb-1">Emploi</label><select value={simData.employment} onChange={(e)=>handleSimChange('employment', e.target.value)} className="w-full p-2 border rounded text-sm bg-white"><option value="0">Sans</option><option value="1">&lt;1an</option><option value="2">1-4ans</option><option value="3">4-7ans</option><option value="4">&gt;7ans</option></select></div>
                <div><label className="block text-xs font-bold mb-1">Logement</label><select value={simData.housing} onChange={(e)=>handleSimChange('housing', e.target.value)} className="w-full p-2 border rounded text-sm bg-white"><option value="0">Locataire</option><option value="1">Propriétaire</option><option value="2">Gratuit</option></select></div>
                <div><label className="block text-xs font-bold mb-1">Compte Courant</label><select value={simData.checking_status} onChange={(e)=>handleSimChange('checking_status', e.target.value)} className="w-full p-2 border rounded text-sm bg-white"><option value="0">&lt;0</option><option value="1">0-200</option><option value="2">&gt;200</option><option value="3">Aucun</option></select></div>
                <div><label className="block text-xs font-bold mb-1">Téléphone</label><select value={simData.own_telephone} onChange={(e)=>handleSimChange('own_telephone', e.target.value)} className="w-full p-2 border rounded text-sm bg-white"><option value="0">Non</option><option value="1">Oui</option></select></div>
              </div>

              <button onClick={handleSimulate} disabled={loadingSim} className="bg-indigo-600 text-white px-6 py-2 rounded-lg hover:bg-indigo-700 flex items-center gap-2 disabled:opacity-50 shadow-sm">
                {loadingSim ? <Loader2 className="w-4 h-4 animate-spin"/> : <Hash className="w-4 h-4"/>} {loadingSim ? 'Calcul en cours...' : 'Générer ID & Prédire'}
              </button>

              {predictionResult && (
                <div className="mt-6 bg-white p-5 rounded-lg border border-gray-200 shadow-md animate-in fade-in slide-in-from-bottom-4">
                   <div className="flex items-center justify-between mb-4 border-b pb-3">
                     <div>
                       <h3 className="font-bold text-lg flex items-center gap-2"> Résultat de la Prédiction</h3>
                       <p className="text-sm text-gray-500 font-mono mt-1">Dossier : <span className="bg-gray-100 px-2 py-0.5 rounded font-bold text-indigo-600">{clientId || 'Génération...'}</span></p>
                     </div>
                     <span className={`px-4 py-2 rounded-full text-white font-bold text-sm shadow-sm ${predictionResult.prediction === 1 ? 'bg-green-500' : 'bg-red-500'}`}>
                       {predictionResult.prediction_label === 'good' || predictionResult.prediction_label === '1' ? '✅ BON PAYEUR' : '❌ MAUVAIS PAYEUR'}
                     </span>
                   </div>
                   <div className="grid grid-cols-2 md:grid-cols-3 gap-4 text-center">
                     <div className="p-3 bg-blue-50 rounded-lg border border-blue-100">
                       <div className="text-xs text-gray-500 uppercase tracking-wide">Confiance du Modèle</div>
                       <div className="text-2xl font-bold text-blue-700 mt-1">{predictionResult.confidence}%</div>
                     </div>
                     <div className="p-3 bg-gray-50 rounded-lg border border-gray-100 col-span-2">
                       <div className="text-xs text-gray-500 uppercase tracking-wide mb-1">Distribution des Probabilités</div>
                       <div className="flex justify-between items-center mt-2">
                         <span className="text-red-600 font-medium text-sm">Risque: {predictionResult.probabilities['bad'] || predictionResult.probabilities['0'] || 0}%</span>
                         <div className="flex-1 mx-3 h-2 bg-gray-200 rounded-full overflow-hidden"><div className="h-full bg-gradient-to-r from-red-400 to-red-500" style={{width:`${predictionResult.probabilities['bad'] || predictionResult.probabilities['0'] || 0}%`}}></div></div>
                         <span className="text-green-600 font-medium text-sm">Sûr: {predictionResult.probabilities['good'] || predictionResult.probabilities['1'] || 0}%</span>
                       </div>
                     </div>
                   </div>
                </div>
              )}
            </section>
          </div>
        )}
      </main>
    </div>
  )
}

export default App