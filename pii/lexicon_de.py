"""Built-in gazetteers for German texts: common first names, surnames, cities, function words.

These are generic public word lists (frequent German given names and surnames, German
cities). They are no case data. Deployment-specific names of known parties come from
``pii.ner.NameList`` (hashed list, optionally from the DMS), not from this file.
"""

from __future__ import annotations

FIRST_NAMES: frozenset[str] = frozenset("""
Alexander Andreas Anton Armin Bernd Bernhard Björn Christian Christoph Daniel David Dennis Dieter Dirk Dominik Eberhard
Erik Felix Florian Frank Friedrich Georg Gerd Gerhard Hans Harald Heiko Heinrich Helmut Henning Holger Jan Jens Joachim
Johannes Jonas Jörg Josef Jürgen Karl Kai Klaus Konrad Lars Leon Lukas Manfred Marc Marcel Marco Markus Martin Matthias
Max Michael Moritz Nils Norbert Olaf Oliver Patrick Paul Peter Philipp Ralf Rainer Reinhard Robert Roland Rolf Sebastian
Stefan Stephan Sven Thomas Thorsten Tim Tobias Udo Ulrich Uwe Volker Walter Werner Wilhelm Wolfgang Yannick
Alexandra Andrea Angelika Anja Anke Anna Annette Antje Barbara Beate Bettina Birgit Brigitte Carina Carolin Christa
Christiane Christina Claudia Cornelia Daniela Diana Doris Dorothea Elke Elisabeth Emilia Eva Franziska Gabriele Gisela
Hannah Heike Helga Ines Ingrid Irene Jana Jessica Johanna Julia Juliane Karin Katharina Katja Kerstin Kirsten Laura
Lena Lisa Maike Manuela Maria Marie Marion Martina Melanie Monika Nadine Nicole Nina Petra Renate Sabine Sandra Sarah
Silke Simone Sonja Stefanie Susanne Sven Tanja Ulrike Ursula Ute Vanessa Verena Vera Waltraud
""".split())

SURNAMES: frozenset[str] = frozenset("""
Albrecht Altmann Arnold Bachmann Bauer Baumann Bayer Bender Berger Bergmann Böhm Brandt Braun Brinkmann Busch Dietrich
Engel Ebert Fischer Förster Franke Friedrich Fuchs Funk Gärtner Günther Graf Groß Haas Hahn Hartmann Heinrich Herrmann
Hoffmann Hofmann Horn Huber Jäger Jansen Jung Kaiser Keller Klein Köhler König Koch Krause Krämer Kraus Krüger Kuhn
Kunz Lang Lange Lehmann Lorenz Maier Mayer Meier Meyer Möller Müller Neumann Otto Pohl Richter Roth Sauer Schäfer
Scholz Schmid Schmidt Schmitt Schneider Schreiber Schröder Schubert Schulte Schulz Schulze Schumacher Schwarz Seidel
Simon Sommer Stein Thomas Vogel Vogt Wagner Walter Weber Weiß Werner Winkler Winter Wolf Wolff Ziegler Zimmermann
""".split())

CITIES: frozenset[str] = frozenset("""
Aachen Augsburg Bamberg Bayreuth Berlin Bielefeld Bochum Bonn Brandenburg Braunschweig Bremen Bremerhaven Chemnitz
Cottbus Darmstadt Dessau Dortmund Dresden Duisburg Düsseldorf Erfurt Erlangen Essen Flensburg Frankfurt Freiburg
Fulda Fürth Gelsenkirchen Gera Gießen Göttingen Greifswald Hagen Halle Hamburg Hamm Hanau Hannover Heidelberg
Heilbronn Herne Hildesheim Ingolstadt Jena Kaiserslautern Karlsruhe Kassel Kiel Koblenz Köln Konstanz Krefeld Leipzig
Leverkusen Lübben Ludwigsburg Ludwigshafen Lüneburg Magdeburg Mainz Mannheim Marburg Moers Mönchengladbach
Mülheim München Münster Neuss Nürnberg Oberhausen Offenbach Oldenburg Osnabrück Paderborn Passau Pforzheim Potsdam
Ratingen Recklinghausen Regensburg Remscheid Reutlingen Rostock Saarbrücken Salzgitter Schwerin Siegen Solingen
Speyer Stralsund Stuttgart Trier Tübingen Ulm Villingen Weimar Wiesbaden Wilhelmshaven Wismar Witten Wolfsburg
Worms Wuppertal Würzburg Zwickau
""".split())

# Words that are capitalised in German but never a name, used to stop name and organisation spans.
FUNCTION_WORDS: frozenset[str] = frozenset("""
der die das den dem des ein eine einer einem einen eines und oder aber doch denn mit von vom zu zum zur bei beim für
gegen über unter nach vor aus an am im in ins auf als wie wenn dass ob auch nur noch schon sehr dieser diese dieses
diesem diesen jener sein seine seiner seinem seinen ihr ihre ihrer ihrem ihren unser unsere unserer unserem unseren
mein meine meiner meinem meinen dein deine ich wir sie er es man bitte danke vielen dank herzlich sehr geehrte
geehrter liebe lieber hallo guten tag morgen abend firma fa. herr herrn frau fräulein
""".split())

# Role nouns that follow an address form: 'Herr Rechtsanwalt Müller'
ROLE_WORDS: frozenset[str] = frozenset("""
Rechtsanwalt Rechtsanwältin Rechtsanwälte Anwalt Anwältin Richter Richterin Staatsanwalt Staatsanwältin Notar Notarin
Kollege Kollegin Kläger Klägerin Beklagte Beklagter Beklagten Mandant Mandantin Zeuge Zeugin Schuldner Schuldnerin
Gläubiger Gläubigerin Antragsteller Antragstellerin Antragsgegner Antragsgegnerin Patient Patientin Vermieter Vermieterin
Mieter Mieterin Geschäftsführer Geschäftsführerin Vorsitzender Vorsitzende Vorsitzenden Sachverständiger Sachverständige
Verwalter Verwalterin Betreuer Betreuerin Insolvenzverwalter Insolvenzverwalterin Steuerberater Steuerberaterin Arzt Ärztin
Doktor Professor Professorin Direktor Direktorin Hauptmann Oberst Major Kommissar Kommissarin Bürgermeister Bürgermeisterin
Inhaber Inhaberin Prokurist Prokuristin Sachbearbeiter Sachbearbeiterin Ansprechpartner Ansprechpartnerin Dr. Prof. Dipl.-Ing.
Betroffene Betroffener Beschuldigte Beschuldigter Beschuldigten Angeklagte Angeklagter Geschädigte Geschädigter Tochter Sohn
Bruder Schwester Ehemann Ehefrau Mutter Vater Nachbar Nachbarin Kunde Kundin Käufer Verkäufer Auftraggeber Auftraggeberin
Bevollmächtigte Bevollmächtigter Kontoinhaber Kontoinhaberin Ehegatte Ehegattin Lebensgefährte Lebensgefährtin Vorstand
Mitarbeiter Mitarbeiterin Zeugen Halter Halterin Eigentümer Eigentümerin Versicherungsnehmer Versicherungsnehmerin
RA Ra Dipl.-Kfm. Dipl.-Jur. StB WP Mag. Ing.
""".split())

ADDRESS_FORMS: tuple[str, ...] = ("Herrn", "Herr", "Frau", "Fräulein", "Eheleute", "Eheleuten", "Familie", "Fam.")

LEGAL_FORMS: tuple[str, ...] = (
    "GmbH & Co. KGaA", "GmbH & Co. KG", "GmbH & Co. OHG", "UG (haftungsbeschränkt)", "gGmbH", "GmbH", "mbH", "AG",
    "KGaA", "KG", "OHG", "UG", "SE", "eG", "GbR", "e. V.", "e.V.", "eV", "Stiftung", "PartG mbB", "PartG", "Ltd.", "Inc.", "S.A.",
)

PUBLIC_BODIES: tuple[str, ...] = (
    "Landessozialgericht", "Landesarbeitsgericht", "Oberverwaltungsgericht", "Verwaltungsgerichtshof", "Oberlandesgericht",
    "Bundesverfassungsgericht", "Bundesverwaltungsgericht", "Bundesarbeitsgericht", "Bundesfinanzhof", "Bundessozialgericht",
    "Bundesgerichtshof", "Verwaltungsgericht", "Amtsgericht", "Landgericht", "Sozialgericht", "Arbeitsgericht",
    "Finanzgericht", "Staatsanwaltschaft", "Generalstaatsanwaltschaft", "Polizeipräsidium", "Polizeiinspektion",
    "Polizeidirektion", "Finanzamt", "Jobcenter", "Landratsamt", "Bezirksamt", "Ordnungsamt", "Standesamt", "Grundbuchamt",
    "Handelsregister", "Rechtsanwaltskammer", "Notarkammer", "Steuerberaterkammer", "Ärztekammer", "Gewerbeaufsichtsamt",
    "Stadtverwaltung", "Gemeindeverwaltung", "Kreisverwaltung", "Sozialamt", "Jugendamt", "Ausländerbehörde", "Bundesagentur für Arbeit",
    "Deutsche Rentenversicherung", "Amt für Soziale Dienste",
)
#: public bodies that have no city suffix
PUBLIC_BODIES_STANDALONE: frozenset[str] = frozenset({
    "Bundesverfassungsgericht", "Bundesverwaltungsgericht", "Bundesarbeitsgericht", "Bundesfinanzhof", "Bundessozialgericht",
    "Bundesgerichtshof", "Bundesagentur für Arbeit", "Deutsche Rentenversicherung",
})

ORG_PREFIX_WORDS: tuple[str, ...] = (
    "Kanzlei", "Rechtsanwaltskanzlei", "Steuerkanzlei", "Praxis", "Autohaus", "Bäckerei", "Metzgerei", "Gasthaus",
    "Hotel", "Restaurant", "Apotheke", "Gärtnerei", "Schreinerei", "Elektro", "Malerbetrieb", "Sanitär", "Fahrschule",
    "Pension", "Tischlerei", "Brauerei", "Reisebüro", "Zahnarztpraxis", "Hausverwaltung", "Immobilien", "Versicherungsbüro",
    "Ingenieurbüro", "Architekturbüro", "Planungsbüro", "Sparkasse", "Kreissparkasse", "Volksbank", "Raiffeisenbank",
    "Stadtwerke", "Notariat", "Steuerberatung", "Autovermietung", "Spedition", "Werkstatt", "Klinik", "Pflegedienst",
)

PERSON_TRIGGER_TITLES: tuple[str, ...] = (
    "Herrn", "Herr", "Frau", "Fräulein", "Dr.", "Prof.", "Rechtsanwalt", "Rechtsanwältin", "RA", "Richter", "Richterin",
    "Zeuge", "Zeugin", "Kläger", "Klägerin", "Beklagter", "Beklagte", "Beklagten", "Mandant", "Mandantin", "Schuldner",
    "Schuldnerin", "Gläubiger", "Gläubigerin", "Antragsteller", "Antragstellerin", "Antragsgegner", "Antragsgegnerin",
    "Patient", "Patientin", "Vermieter", "Vermieterin", "Mieter", "Mieterin", "Notar", "Notarin", "Staatsanwalt",
    "Staatsanwältin", "Geschäftsführer", "Geschäftsführerin", "Inhaber", "Inhaberin", "Steuerberater", "Steuerberaterin",
    "Sachverständiger", "Sachverständige", "Sachverständigen", "Verwalter", "Verwalterin", "Betreuer", "Betreuerin",
    "Ansprechpartner", "Ansprechpartnerin", "Sachbearbeiter", "Sachbearbeiterin", "Kollege", "Kollegin", "Kollegen",
    "Eheleute", "Eheleuten", "Familie", "Fam.", "Mag.", "Dipl.-Ing.", "Dipl.-Kfm.", "Dipl.-Jur.", "Ing.",
    "Betroffene", "Betroffener", "Beschuldigte", "Beschuldigter", "Beschuldigten", "Angeklagte", "Angeklagter",
    "Geschädigte", "Geschädigter", "Tochter", "Sohn", "Bruder", "Schwester", "Ehemann", "Ehefrau", "Mutter", "Vater",
    "Nachbar", "Nachbarin", "Kunde", "Kundin", "Käufer", "Verkäufer", "Auftraggeber", "Auftraggeberin", "Bevollmächtigte",
    "Bevollmächtigter", "Kontoinhaber", "Kontoinhaberin", "Ehegatte", "Lebensgefährte", "Lebensgefährtin", "Halter",
    "Halterin", "Eigentümer", "Eigentümerin", "Versicherungsnehmer", "Versicherungsnehmerin", "Mitarbeiter", "Mitarbeiterin",
)
