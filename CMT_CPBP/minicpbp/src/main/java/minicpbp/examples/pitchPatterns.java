package minicpbp.examples;

import static minicpbp.cp.Factory.makeIntVar;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Map;
import java.util.Scanner;
import java.util.Set;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;

import jep.Jep;
import jep.JepException;
import jep.SharedInterpreter;
import minicpbp.cp.Factory;
import minicpbp.engine.core.Constraint;
import minicpbp.engine.core.IntVar;
import minicpbp.engine.core.Solver;
import minicpbp.util.exception.InconsistencyException;

public class pitchPatterns {
    public static final int nbVar = 128;
    public static final int nbVarPerBar = 16;
    public static final int nbBar = nbVar / nbVarPerBar;
    public static final int nbVal = 50;

    public static final int rhythmOnsetToken = 2;
    public static final int rhythmHoldToken = 1;
    public static final int rhythmRestToken = 0;
    public static final int pitchHoldToken = 48;
    public static final int pitchRestToken = 49;
    public static double[][] sectionPositionsPitch; 
    public static double[][] sectionPositionsInterval;
    public static double oracleWeight = 1;

    public static void main(String[] args) {
        redirectStdout();
        // System.out.println(args[0]);
        // String filename = args[0];
        // int nbSample = Integer.parseInt(args[1]);
        // int idx = Integer.parseInt(args[2]);
        int seed = Integer.parseInt(args[0]);
        int key = Integer.parseInt(args[1]);
        String filename = args[2];
        

        try (Jep jepInterpreter = new SharedInterpreter()){
            // Get the current working directory and construct Python path
            // We're in minicpbp/, so getParent() gives us the parent directory (CMT_CPBP_Clean)
            String userDirectory = Paths.get("").toAbsolutePath().getParent().toString();
            String pythonPath = userDirectory.replace("\\", "/");
            
            jepInterpreter.eval("import os");
            jepInterpreter.set("python_path", pythonPath);
            jepInterpreter.eval("os.chdir(python_path)");
            jepInterpreter.eval("import sys");
            String projectRoot = "C:/Users/lcdem/OneDrive/Documents/Polytechnique/Maitrise/Recherche/CMT_CPBP/CMT_CPBP_Clean";
            jepInterpreter.set("project_root", projectRoot);
            jepInterpreter.eval("os.chdir(project_root)");
            jepInterpreter.exec("if project_root not in sys.path:\n\t sys.path.insert(0, project_root)");
            Object pySysPath = jepInterpreter.getValue("sys.path");
            System.out.println("=> Python sys.path now contains:");
            System.out.println(pySysPath);
            jepInterpreter.eval("import cmt_methods");            

            jepInterpreter.set("seed", seed);
            jepInterpreter.eval("model, pitch_result, rhythm_result, rhythm_emb, chord_hidden = cmt_methods.initialization_pitch(seed)");
            Object model = jepInterpreter.getValue("model");
            Object rhythm_result = jepInterpreter.getValue("rhythm_result");
            Object pitch_result = jepInterpreter.getValue("pitch_result");
            Object chord_hidden = jepInterpreter.getValue("chord_hidden");
            
            int nbSamples = 1;

            for (int sample = 0; sample < nbSamples; sample++) {
                sectionPositionsPitch = new double[][] {};//readSections("notes"); // new double[][]{{0.625, 0.75, 0.875, 1.0}, {0.5, 0.5625, 0.75, 0.8125}};
                sectionPositionsInterval = new double[][] {};//readSections("intervals"); //{{ 0.625, 0.75 }, {0.875, 1}}; new double[][]{{0.625, 0.75, 0.875, 1.0}, {0.5, 0.5625, 0.75, 0.8125}};
                String[] chords = readChordFile();
                jepInterpreter.set("sample", sample);

                // Create the solver
                Solver cp = Factory.makeSolver();

                IntVar[] x = new IntVar[nbVar];
                for (int i = 0; i < nbVar; i++) {
                    x[i] = makeIntVar(cp, 0, nbVal - 1);
                    x[i].setName("x" + "[" + i + "]");
                }
                
                // Use Python function to get rhythm_result as list (more reliable than parsing toString())
                jepInterpreter.eval("rhythm_result_list = cmt_methods.get_rhythm_result_list(rhythm_result)");
                Object rhythm_result_list = jepInterpreter.getValue("rhythm_result_list[0]");
                System.out.println("rhythm_result_list.getClass()");
                System.out.println(rhythm_result_list.getClass());
                ArrayList rhythmTokens = (ArrayList) rhythm_result_list;
                System.out.println("rhythmTokens LIST");
                System.out.println(rhythmTokens.toString());
                
                // Use actual size from rhythmTokens instead of constant nbVar
                int actualNbVar = rhythmTokens.size();
                System.out.println("Actual nbVar from rhythmTokens: " + actualNbVar);
                System.out.println("Expected nbVar (constant): " + nbVar);
                if (actualNbVar != nbVar) {
                    System.out.println("WARNING: rhythmTokens size (" + actualNbVar + ") differs from expected nbVar (" + nbVar + ")");
                }
                // Use actualNbVar to avoid ArrayIndexOutOfBoundsException
                int[] rhythmResult = new int[nbVar];
                for(int i = 0; i < nbVar; i++) {
                    Long rhythmValue = (Long) rhythmTokens.get(i);
                    rhythmResult[i] = rhythmValue.intValue();
                }
                                
                jepInterpreter.eval("pitch_result_list = cmt_methods.get_pitch_result_list(pitch_result)");

                Object pitch_result_list = jepInterpreter.getValue("pitch_result_list[0]");
                System.out.println("pitch_result_list.getClass()");
                System.out.println(pitch_result_list.getClass());
                ArrayList pitchTokens = (ArrayList) pitch_result_list;
                System.out.println("pitchTokens LIST");
                System.out.println(pitchTokens.toString());
                System.out.println("pitchTokens size: " + pitchTokens.size());
                System.out.println("Expected nbVar: " + nbVar);

                // List<String> pitchTokens = Arrays.asList(pitchTokenString.split(","));
                if (pitchTokens.size() != nbVar) {
                    System.out.println("WARNING: pitchTokens size (" + pitchTokens.size() + ") differs from expected nbVar (" + nbVar + ")");
                }

                int[] pitchResult = new int[nbVar];
                for(int i = 0; i < nbVar; i++) {
                    Long pitchValue = (Long) pitchTokens.get(i);
                    pitchResult[i] = pitchValue.intValue();
                    System.out.println(pitchResult[i]);
                }               

                
                create_constraints(cp, x, key, chords, rhythmResult);
                

                for (int tokenIdx = 0; tokenIdx < nbVar; tokenIdx++){
                    // if(tokenIdx == 2 || tokenIdx == 34){
                    //     System.out.println("Domaine du jeton DÉBUT génération: " + tokenIdx);
                    //     System.out.println(x[tokenIdx].toString());
                    // }

                    // Get marginals from CMT layers - forward
                    jepInterpreter.set("model", model);

                    jepInterpreter.set("rhythm_result", rhythm_result);
                    jepInterpreter.set("pitch_result", pitch_result);

                    
                    jepInterpreter.set("chord_hidden", chord_hidden);
                    jepInterpreter.set("token_idx", tokenIdx);
                    
                    jepInterpreter.eval("pitch_out = cmt_methods.decoding_pitch(model, token_idx, pitch_result, chord_hidden, rhythm_emb, seed)");
                    Object pitch_out = jepInterpreter.getValue("pitch_out");

                    System.out.println("pitch_out");
                    System.out.println(pitch_out);
                    System.out.println(pitch_out.toString());

                    float[] cmtProbDist = new float[nbVal];
                    System.out.println("CMT probabilities, jeton " + tokenIdx);
                    for(int i = 0; i < nbVal; i++) {
                        jepInterpreter.set("i", i);
                        jepInterpreter.eval("prob_single_value = cmt_methods.get_single_CMT_prob(pitch_out, sample, i)");
                        Double probSingleValueDouble = (Double) jepInterpreter.getValue("prob_single_value");
                        cmtProbDist[i] = probSingleValueDouble.floatValue();
                        System.out.print(cmtProbDist[i]+" ");
                    }
                    System.out.println();
  
                    jepInterpreter.set("sample", sample);  
                    
                    int[] previouslyFixedPitchTokens = new int[tokenIdx];
                    for(int i = 0; i < tokenIdx; i++) {
                        Long stupid_long = (long) (pitchTokens.get(i));
                        previouslyFixedPitchTokens[i] = stupid_long.intValue();
                    }
                    

                    double[] marginals = get_marginals(cp, x, tokenIdx, cmtProbDist, previouslyFixedPitchTokens, rhythmResult);

                    jepInterpreter.set("marginals", marginals);
                    // jepInterpreter.set("rhythm_out", rhythm_out);
                    jepInterpreter.eval("pitch_result = cmt_methods.sample_pitch_token(token_idx, marginals, pitch_result)");
                    pitch_result = jepInterpreter.getValue("pitch_result");
                    
                    jepInterpreter.eval("pitch_result_list = cmt_methods.get_pitch_result_list(pitch_result)");

                    pitch_result_list = jepInterpreter.getValue("pitch_result_list[0]");
                    pitchTokens = (ArrayList) pitch_result_list;

                    for(int i = 0; i < tokenIdx; i++) {
                        Long stupid_long = (long) (pitchTokens.get(i));
                        previouslyFixedPitchTokens[i] = stupid_long.intValue();
                    }
                    
                }
                System.out.println("Tableau");
                for (int i = 0; i < nbVar; i++) {
                    System.out.print(x[i] + " ");
                }
            }
            FileWriter fileWriter = new FileWriter("minicpbp/src/main/java/minicpbp/examples/data/MusicCP/results_pitch.txt", false);
            for (int i = 0; i < nbVar; i++) {
                jepInterpreter.set("index", i);
                jepInterpreter.eval("pitch_result_value = cmt_methods.tensor_values_by_index(pitch_result, index)");
                Double pitch_value_double = (Double) jepInterpreter.getValue("pitch_result_value");
                fileWriter.write(pitch_value_double+" ");
            }
            fileWriter.close();
            jepInterpreter.close();
            //jepInterpreter.eval("os.chdir(\"/home/lidem/projects/def-pesantg/lidem/CMT_CPBP/minicpbp/src/main/java/\")");

        }
        catch (JepException e) {
           System.err.println("Error : " + e.getMessage()) ;
           e.printStackTrace();
           System.exit(1) ;
        }
        catch (Exception e) {
            System.err.println("Error 1: " + e.getMessage()) ;
            e.printStackTrace();
            
            System.exit(1) ;
        }  
    }

    public static void create_constraints(Solver cp, IntVar[] x, int key, String[] chords, int[] rhythmTokens) {

        IntVar[] x_converted = new IntVar[nbVar];
        for (int i = 0; i < nbVar; i++) {
            x_converted[i] = notesConverter(cp, key, x[i], chords, i);
            x_converted[i].setName("x_converted"+"["+i+"]");
        }
        
        int[][] conversion = new int[nbVar][nbVal];
        for(int i = 0; i < nbVar; i++){
            for(int k = 0; k < nbVal; k++){
                conversion[i][k] = noteConverter(cp, key, k, chords, i);
            }
        }
        
        for(int i = 0; i < nbVar; i++){
            cp.post(Factory.element(conversion[i], x[i], x_converted[i]));
            
        }

        // Notes 
        for (int i = 0; i < sectionPositionsPitch.length; i++) {
            int startK = (int) Math.round(sectionPositionsPitch[i][0] * nbVar);
            int endK = (int) Math.round(sectionPositionsPitch[i][1] * nbVar);
            int startM = (int) Math.round(sectionPositionsPitch[i][2] * nbVar);
            int endM = (int) Math.round(sectionPositionsPitch[i][3] * nbVar);

            int m = startM;
            for (int k = startK; k < endK; k++) {
                
                if (rhythmTokens[k] == rhythmOnsetToken) {

                    while(m < endM && rhythmTokens[m] != rhythmOnsetToken) {
                        m++;
                    }
                    if(m < endM && rhythmTokens[m] == rhythmOnsetToken) {
                        // IntVar bou = Factory.quotient(x[k], makeIntVar(cp, 12, 12));
                        // d = bou.fillArray(;)
                        // for (int l = 0; l < d.length; l++) {
                        //     System.err.println("d[l]");
                        // }
                        // throw new Exception("Bou");
                        // cp.post(Factory.equal(Factory.quotient(x[k], makeIntVar(cp, 12, 12)), Factory.quotient(x[m], makeIntVar(cp, 12, 12))));
                        cp.post(Factory.lessOrEqual(Factory.sum(new IntVar[]{x[k], Factory.minus(x[m])}), makeIntVar(cp, 11, 11)));
                        cp.post(Factory.largerOrEqual(Factory.sum(new IntVar[]{x[k], Factory.minus(x[m])}), makeIntVar(cp, -11, -11)));
                        cp.post(Factory.equal(x_converted[k], x_converted[m]));
                        m++;
                    }
                }
            }
        }
        // Intervals
        for (int i = 0; i < sectionPositionsInterval.length; i++) {
                int startK = (int) Math.round(sectionPositionsInterval[i][0] * nbVar);
                int endK = (int) Math.round(sectionPositionsInterval[i][1] * nbVar);
                int startM = (int) Math.round(sectionPositionsInterval[i][2] * nbVar);
                int endM = (int) Math.round(sectionPositionsInterval[i][3] * nbVar);


                // int k = startK + 1;
                int previousK = -1;
                int previousM = -1;
                int m = startM;
                for (int k = startK; k < endK; k++) {

                    if (rhythmTokens[k] == rhythmOnsetToken) {

                        if(previousK != -1 && rhythmTokens[previousK] == rhythmOnsetToken) {

                            while(m != endM) { // on veut que m conserve son index précédent

                                if (rhythmTokens[m] == rhythmOnsetToken) {

                                    if (previousM != -1 && rhythmTokens[previousM] == rhythmOnsetToken) {

                                        // cp.post(Factory.equal(Factory.quotient(x[k], makeIntVar(cp, 12, 12)), Factory.quotient(x[m], makeIntVar(cp, 12, 12))));
                                        cp.post(Factory.lessOrEqual(Factory.sum(new IntVar[]{x[k], Factory.minus(x[m])}), makeIntVar(cp, 11, 11)));
                                        cp.post(Factory.largerOrEqual(Factory.sum(new IntVar[]{x[k], Factory.minus(x[m])}), makeIntVar(cp, -11, -11)));

                                        cp.post(Factory.lessOrEqual(Factory.sum(new IntVar[]{x[previousK], Factory.minus(x[previousM])}), makeIntVar(cp, 11, 11)));
                                        cp.post(Factory.largerOrEqual(Factory.sum(new IntVar[]{x[previousK], Factory.minus(x[previousM])}), makeIntVar(cp, -11, -11)));

                                        cp.post(Factory.equal(Factory.sum(new IntVar[]{x_converted[k], Factory.minus(x_converted[previousK])}), Factory.sum(new IntVar[]{x_converted[m], Factory.minus(x_converted[previousM])})));
                                        previousK = k;
                                        previousM = m;
                                        m++;
                                        break;
                                    }
                                    previousM = m;
                                    
                                }
                                m++;
                            }
                        }
                        previousK = k; 
                    }
                }
        }
    }

    public static double[] get_marginals(Solver cp, IntVar[] x, int tokenIdx, float[] CMTProbDistribution, int[] previouslyFixedTokens, int[] rhythmResult) {
        try {
            // if(tokenIdx == 0 || tokenIdx == 32){
            //     System.out.println("Domaine du jeton AVANT INIT: " + tokenIdx);
            //     System.out.println(x[tokenIdx].toString());
            // }
            initVar(x, nbVar, nbVal, tokenIdx, previouslyFixedTokens, CMTProbDistribution, rhythmResult);
            // if(tokenIdx == 0 || tokenIdx == 32){
            //     System.out.println("Domaine du jeton APRÈS INIT: " + tokenIdx);
            //     System.out.println(x[tokenIdx].toString());
            // }

            // Initialize marginals for the variable being fixed (current token in the CMT)
            double[] marginal = new double[nbVal];
            int[] values = new int[nbVal];
            for (int i = 0; i < nbVal; i++) {
                marginal[i] = (x[tokenIdx].contains(i) ? (double) CMTProbDistribution[i] : 0);
                values[i] = i;
            }

            Constraint oracle = Factory.oracle(x[tokenIdx], values, marginal);
            double oracleWeight = 1.0;
            oracle.setWeight(oracleWeight);
            cp.post(oracle);

            cp.setTraceBPFlag(true);
            cp.fixPoint();
            cp.vanillaBP(5);


            double[] cpbp_marginals = new double[nbVal];
            
            for (int i = 0; i < nbVal; i++) {
                cpbp_marginals[i] = (x[tokenIdx].contains(i) ? x[tokenIdx].marginal(i) : 0);
            }

            return cpbp_marginals;
        }
        catch (InconsistencyException e) {
            System.err.println("Error 2: " + "Inconsistency Exception");
            e.printStackTrace();
            System.exit(2) ;
            return new double[]{1.0, 0.0, 0.0};
        }
        catch (Exception  e) {
            System.err.println("Error 3: " + e.getMessage());
            e.printStackTrace();
            System.exit(3);
            return new double[]{1.0, 0.0, 0.0};
        }
    }

    public static void redirectStdout() {
        try {
            // Create file in the same directory as this Java file
            // From minicpbp/src/main/java/, go to minicpbp/examples/
            String debugPath = "minicpbp/examples/BP_debug_notes.txt";
            // Ensure parent directory exists
            File debugFile = new File(debugPath);
            debugFile.getParentFile().mkdirs();
            PrintStream fileOut = new PrintStream(debugFile);
            System.setOut(fileOut);
        }
        catch(FileNotFoundException e) {
            System.err.println("Error 1: " + e.getMessage()) ;
            System.exit(1) ;
        }
        catch(IOException e) {
            System.err.println("Error creating directory: " + e.getMessage()) ;
            System.exit(1) ;
        }
    }

    public static void initVar(IntVar[] x, int nbVar, int nbVal, int idx, int[] previouslyFixedTokens, float[] CMTProbs, int[] rhythmResult){
        // set value of previously fixed vars
        if (idx != 0) {
            x[idx-1].assign(previouslyFixedTokens[idx-1]);
        }

        // read current rhythm token
        int rhythmToken = rhythmResult[idx];
        if (rhythmToken == rhythmOnsetToken) {
            x[idx].remove(pitchHoldToken);
            x[idx].remove(pitchRestToken);
        }
        else {
            x[idx].assign(rhythmToken == rhythmHoldToken ? pitchHoldToken : pitchRestToken);
        }

        x[idx].normalizeMarginals();


    }

    public static double[][] readSections(String type) {
        
        double[][] sections = {};

        ObjectMapper objectMapper = new ObjectMapper();
        try {
            // Assuming the JSON file is named "sections_your_title_here.json"
            File file = new File("minicpbp/src/main/java/minicpbp/examples/data/MusicCP/"+type+"_sections.json");
            
            // Use TypeReference to inform Jackson about the Map's structure
            Map<String, double[][]> result = objectMapper.readValue(file, new TypeReference<Map<String, double[][]>>() {});

            sections = result.get("sections");
            
        } catch (IOException e) {
            e.printStackTrace();
        } 
            
        return sections;
    }

    public static String[] readChordFile()  {
        File file = new File("minicpbp/src/main/java/minicpbp/examples/data/MusicCP/Chords.csv");
        
        ArrayList<String> tempChords = new ArrayList<>();
        try (Scanner scanner = new Scanner(file)) {
            while (scanner.hasNextLine()) {
                String line = scanner.nextLine();
                // Splitting the line by commas and adding all elements to the temporary list
                for (String chord : line.split(",")) {
                    tempChords.add(chord);
                }
            }
        }
        catch(FileNotFoundException e) {
            System.err.println("Error 1 ( Chords.csv ): " + e) ;
            System.exit(1) ;
        }
        // Converting the ArrayList to a String array
        String[] chords = tempChords.toArray(new String[0]);
        return chords;
    }

    public static IntVar notesConverter(Solver cp, int key, IntVar note, String[] chords, int indexCurrentNote) {
        ArrayList<Integer> majorDegrees = new ArrayList<Integer>(Arrays.asList(1, 3, 5, 6, 8, 10, 12));
        ArrayList<Integer> minorDegrees = new ArrayList<Integer>(Arrays.asList(1, 3, 4, 6, 8, 9, 12));
        
        int currentMode = conversion(key, chords, indexCurrentNote);

        Set<Integer> domainValues = new HashSet<Integer>();

        int[] noteDomain = new int[note.size()];
        note.fillArray(noteDomain);
        for (int i = 0; i < note.size(); i++) { // pour chaque valeur du domaine
            int noteValue = noteDomain[i];
            if (noteValue != pitchHoldToken && noteValue != pitchRestToken) { // on ne veut pas modifier les valeurs de hold et rest
                if (note.contains(noteValue)) {
                    int relativeNote = (noteValue - currentMode) % 12 + 1;
                    // int octave = ((int) ((noteValue - currentMode) / 12)) + 1;
                    // octave = octave > 3 ? 3 : octave;
                    
                    int scaleDegree; 
                    if (majorDegrees.contains(relativeNote)) {
                        scaleDegree = (majorDegrees.indexOf(relativeNote) + 1) * 2 - 1;
                    }
                    else { // cette valeur du domaine, étant donné l'accord en cours, serait une note étrangère
                        scaleDegree = ((int)(majorDegrees.indexOf(relativeNote - 1) * 2) + 3) - 1;
                    }
                    domainValues.add(scaleDegree ); //* octave
                }
            }
        }
        domainValues.add(pitchHoldToken);
        domainValues.add(pitchRestToken);
        IntVar convertedNote = makeIntVar(cp, domainValues);

        return convertedNote;

    }

    public static int noteConverter(Solver cp, int key, int note, String[] chords, int indexCurrentNote) {
        ArrayList<Integer> majorDegrees = new ArrayList<Integer>(Arrays.asList(1, 3, 5, 6, 8, 10, 12));
        ArrayList<Integer> minorDegrees = new ArrayList<Integer>(Arrays.asList(1, 3, 4, 6, 8, 9, 12));
        
        int currentMode = conversion(key, chords, indexCurrentNote);

        int scaleDegree; 
        if (note != pitchHoldToken && note != pitchRestToken) { // on ne veut pas modifier les valeurs de hold et rest
            int relativeNote = (note - currentMode) % 12 + 1;
            // int octave = ((int) ((note - currentMode) / 12)) + 1;
            // octave = octave > 3 ? 3 : octave;

            if (majorDegrees.contains(relativeNote)) {
                scaleDegree = (majorDegrees.indexOf(relativeNote) + 1) * 2 - 1;
            }
            else { // cette valeur du domaine, étant donné l'accord en cours, serait une note étrangère
                scaleDegree = ((int)(majorDegrees.indexOf(relativeNote - 1) * 2) + 3) - 1;
            }

            // scaleDegree *= octave;
        
            
        }
        else {
            scaleDegree = note == pitchHoldToken ? pitchHoldToken : pitchRestToken;
        }

        return scaleDegree; 
    }

    public static int conversion(int key, String[] chords, int indexCurrentNote) {
        ArrayList<Integer> majorDegrees = new ArrayList<Integer>(Arrays.asList(1, 3, 5, 6, 8, 10, 12));
        ArrayList<Integer> minorDegrees = new ArrayList<Integer>(Arrays.asList(1, 3, 4, 6, 8, 9, 12));
        
        String currentChord = chords[indexCurrentNote];
        int currentMode = 0;
        if(currentChord.contains("mixte")) {
            String modeDegree = currentChord.substring(currentChord.indexOf("mixte")-1, currentChord.indexOf("mixte"));
            currentMode = key + minorDegrees.get((Integer.parseInt(modeDegree) - 1)) - 1;
        }
        else if(currentChord.contains("/2") || (currentChord.contains("/7"))) {
            String modeDegree = currentChord.substring(currentChord.length()-1, currentChord.length());
            currentMode = key + minorDegrees.get((Integer.parseInt(modeDegree) - 1)) - 1;
        }
        else {
            String modeDegree = currentChord.substring(currentChord.length()-1, currentChord.length());
            currentMode = key + majorDegrees.get((Integer.parseInt(modeDegree) - 1)) - 1; // 
        }

        return currentMode;
    }

    public static int findOctave(Solver cp, int key, int note, String[] chords, int indexCurrentNote) {        
        int currentMode = conversion(key, chords, indexCurrentNote);

        int octave; 
        if (note != pitchHoldToken && note != pitchRestToken) { // on ne veut pas modifier les valeurs de hold et rest

            octave = ((int) ((note - currentMode) / 12)) + 1;
            octave = octave > 3 ? 3 : octave;              
        }
        else {
            octave = note == pitchHoldToken ? pitchHoldToken : pitchRestToken;
        }

        return octave;            

    }

}
